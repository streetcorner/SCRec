"""Implements the SCRec encoder and its training and inference objectives.

Training aligns local embeddings with the first-order HiPPR view and uses both
orders for global BPR. Inference ranks items using the local encoder alone.
"""

import torch
import torch.nn as nn

from utils import sparse_dropout, spmm


class simRec(nn.Module):
    """Learns user and item embeddings from a bipartite interaction graph."""

    def __init__(self, n_u, n_i, d, ppm, train_csr, adj_norm, args, device):
        super(simRec, self).__init__()
        # All views start from the same two trainable embedding tables.
        self.E_u_0 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_u, d)))
        self.E_i_0 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_i, d)))
        self.n_u = n_u
        self.train_csr = train_csr
        self.adj_norm = adj_norm
        self.l = args.gnn_layer
        self.temp = args.temp
        self.lambda_1 = args.lambda1
        self.dropout = args.dropout
        self.E_u = None
        self.E_i = None
        self.device = device
        self.ppm1 = ppm[1]
        self.ppm2 = ppm[2]
        self.shared_global_operator = args.global_operator != "p12"

    def encode_catalog(self):
        """Caches layer-summed local embeddings for full-catalog scoring."""
        user_layers = [self.E_u_0]
        item_layers = [self.E_i_0]
        for _ in range(self.l):
            # Both sides receive messages from the preceding layer.
            users, items = user_layers[-1], item_layers[-1]
            user_layers.append(spmm(self.adj_norm, items, items.device))
            item_layers.append(spmm(self.adj_norm.T, users, users.device))
        self.E_u = sum(user_layers)
        self.E_i = sum(item_layers)

    def forward(
        self,
        n_id,
        A_sub_bip,
        ppm1_sub,
        ppm2_sub,
        u_sub_global,
        i_sub_global,
        pos,
        neg,
        test=False,
    ):
        """Scores users in the catalog or computes a sampled training objective.

        Args:
            n_id: Global user IDs to rank when test is true.
            A_sub_bip: Normalized user-by-item adjacency of the sampled batch.
            ppm1_sub: Edge HiPPR operator in batch vertex order.
            ppm2_sub: Triangle HiPPR operator in the same vertex order.
            u_sub_global: Global IDs of sampled users.
            i_sub_global: Global item IDs, offset by the number of users.
            pos: One positive local item index per sampled user.
            neg: One negative local item index per sampled user.
            test: Whether to rank the catalog using the full local encoder.

        Returns:
            Ranked item IDs at inference, or (total, BPR, weighted alignment)
            losses during training.
        """
        if test:
            # Filter known training interactions before returning the item
            # order.
            self.encode_catalog()
            preds = self.E_u[n_id] @ self.E_i.T
            mask = self.train_csr[n_id.cpu().numpy()].toarray()
            mask = torch.Tensor(mask).to(self.device)
            preds = preds * (1 - mask) - 100000000.0 * mask
            predictions = preds.argsort(descending=True)
            return predictions
        else:
            # In a sampled graph, users occupy the first rows, followed by
            # items.
            E_u_list_sub = [None] * (self.l + 1)
            E_i_list_sub = [None] * (self.l + 1)
            Z_u_list_sub1 = [None] * (self.l + 1)
            Z_i_list_sub1 = [None] * (self.l + 1)
            Z_u_list_sub2 = [None] * (self.l + 1)
            Z_i_list_sub2 = [None] * (self.l + 1)
            E_u_list_sub[0] = Z_u_list_sub1[0] = Z_u_list_sub2[0] = self.E_u_0[
                u_sub_global
            ]
            E_i_list_sub[0] = Z_i_list_sub1[0] = Z_i_list_sub2[0] = self.E_i_0[
                i_sub_global - self.n_u
            ]
            for layer in range(1, self.l + 1):
                # Each direction gets its own edge-dropout draw during training.
                E_u_list_sub[layer] = torch.spmm(
                    sparse_dropout(A_sub_bip, self.dropout, self.training),
                    E_i_list_sub[layer - 1],
                )
                E_i_list_sub[layer] = torch.spmm(
                    sparse_dropout(A_sub_bip, self.dropout, self.training).transpose(
                        0, 1
                    ),
                    E_u_list_sub[layer - 1],
                )
                # HiPPR acts on layer-zero embeddings at every propagation
                # depth.
                Z_input = torch.cat([E_u_list_sub[0], E_i_list_sub[0]], dim=0).to(
                    self.device
                )
                Z1_cpu = ppm1_sub.matmul(Z_input)
                if self.shared_global_operator:
                    Z2_cpu = Z1_cpu
                else:
                    Z2_cpu = ppm2_sub.matmul(Z_input)
                num_u_sub = len(u_sub_global)
                Z_u_list_sub1[layer] = Z1_cpu[:num_u_sub]
                Z_i_list_sub1[layer] = Z1_cpu[num_u_sub:]
                Z_u_list_sub2[layer] = Z2_cpu[:num_u_sub]
                Z_i_list_sub2[layer] = Z2_cpu[num_u_sub:]
            # Layer zero contributes to every view's final representation.
            Z_u_norm_1 = sum(Z_u_list_sub1)
            Z_i_norm_1 = sum(Z_i_list_sub1)
            Z_u_norm_2 = sum(Z_u_list_sub2)
            Z_i_norm_2 = sum(Z_i_list_sub2)
            E_u_norm = sum(E_u_list_sub)
            E_i_norm = sum(E_i_list_sub)
            uids = torch.arange(num_u_sub, device=self.device).long()
            assert pos.numel() > 0 and neg.numel() > 0
            iids = torch.cat([pos, neg], dim=0)
            # Align the first-order view and clip the positive logits.
            logits_u1 = Z_u_norm_1[uids] @ E_u_norm.T / self.temp
            logits_i1 = Z_i_norm_1[iids] @ E_i_norm.T / self.temp
            neg_score = torch.logsumexp(logits_u1, dim=1).mean()
            neg_score += torch.logsumexp(logits_i1, dim=1).mean()
            pos_score = (
                torch.clamp(
                    (Z_u_norm_1[uids] * E_u_norm[uids]).sum(1) / self.temp, -5.0, 5.0
                ).mean()
                + torch.clamp(
                    (Z_i_norm_1[iids] * E_i_norm[iids]).sum(1) / self.temp, -5.0, 5.0
                ).mean()
            )
            loss_s = self.lambda_1 * (-pos_score + neg_score)
            # Local BPR compares each user's sampled positive and negative
            # items.
            u_emb = E_u_norm[uids]
            pos_emb = E_i_norm[pos]
            neg_emb = E_i_norm[neg]
            pos_scores = (u_emb * pos_emb).sum(-1)
            neg_scores = (u_emb * neg_emb).sum(-1)
            loss_r = -(pos_scores - neg_scores).sigmoid().log().mean()
            # Concatenating the two orders adds their dot products in one global
            # BPR term.
            u_emb_high = torch.cat([Z_u_norm_1[uids], Z_u_norm_2[uids]], dim=1)
            pos_emb_high = torch.cat([Z_i_norm_1[pos], Z_i_norm_2[pos]], dim=1)
            neg_emb_high = torch.cat([Z_i_norm_1[neg], Z_i_norm_2[neg]], dim=1)
            pos_scores_high = (u_emb_high * pos_emb_high).sum(-1)
            neg_scores_high = (u_emb_high * neg_emb_high).sum(-1)
            loss_r_high = -(pos_scores_high - neg_scores_high).sigmoid().log().mean()
            loss_r = loss_r + loss_r_high
            loss = loss_r + loss_s
            return (loss, loss_r, loss_s)
