"""SCRec local encoder, first-order alignment and joint first/second-order ranking."""

import torch
import torch.nn as nn

from utils import sparse_dropout, spmm


class simRec(nn.Module):
    def __init__(self, n_u, n_i, d, ppm, train_csr, adj_norm, args, device):
        super(simRec, self).__init__()
        self.E_u_0 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_u, d)))
        self.E_i_0 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_i, d)))
        self.n_u = n_u
        self.n_i = n_i
        self.train_csr = train_csr
        self.adj_norm = adj_norm
        self.l = l = args.gnn_layer
        self.E_u_list = [None] * (l + 1)
        self.E_i_list = [None] * (l + 1)
        self.E_u_list[0] = self.E_u_0
        self.E_i_list[0] = self.E_i_0
        self.G_u_list = [None] * (l + 1)
        self.G_i_list = [None] * (l + 1)
        self.Z_u_list_1 = [None] * (l + 1)
        self.Z_i_list_1 = [None] * (l + 1)
        self.Z_u_list_2 = [None] * (l + 1)
        self.Z_i_list_2 = [None] * (l + 1)
        self.temp = args.temp
        self.lambda_1 = args.lambda1
        self.lambda_2 = args.lambda2
        self.lambda_3 = args.lambda3
        self.dropout = args.dropout
        self.act = nn.LeakyReLU(0.5)
        self.batch_user = args.batch_user
        self.E_u = None
        self.E_i = None
        self.device = device
        self.ppm1 = ppm[1]
        self.ppm2 = ppm[2]
        self.shared_global_operator = args.global_operator != "p12"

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
        if test == True:
            self.G_u_list[0] = self.E_u_0
            self.G_i_list[0] = self.E_i_0
            for layer in range(1, self.l + 1):
                self.G_u_list[layer] = spmm(
                    self.adj_norm,
                    self.G_i_list[layer - 1],
                    self.G_i_list[layer - 1].device,
                )
                self.G_i_list[layer] = spmm(
                    self.adj_norm.T,
                    self.G_u_list[layer - 1],
                    self.G_i_list[layer - 1].device,
                )
            self.E_u = sum(self.G_u_list)
            self.E_i = sum(self.G_i_list)
            preds = self.E_u[n_id] @ self.E_i.T
            mask = self.train_csr[n_id.cpu().numpy()].toarray()
            mask = torch.Tensor(mask).to(self.device)
            preds = preds * (1 - mask) - 100000000.0 * mask
            predictions = preds.argsort(descending=True)
            return predictions
        else:
            E_u_list_sub = [None] * (self.l + 1)
            E_i_list_sub = [None] * (self.l + 1)
            Z_u_list_sub1 = [None] * (self.l + 1)
            Z_i_list_sub1 = [None] * (self.l + 1)
            Z_u_list_sub2 = [None] * (self.l + 1)
            Z_i_list_sub2 = [None] * (self.l + 1)
            G_u_list_sub = [None] * (self.l + 1)
            G_i_list_sub = [None] * (self.l + 1)
            E_u_list_sub[0] = Z_u_list_sub1[0] = Z_u_list_sub2[0] = self.E_u_0[
                u_sub_global
            ]
            E_i_list_sub[0] = Z_i_list_sub1[0] = Z_i_list_sub2[0] = self.E_i_0[
                i_sub_global - self.n_u
            ]
            for layer in range(1, self.l + 1):
                G_u_list_sub[layer] = torch.spmm(
                    sparse_dropout(A_sub_bip, self.dropout, self.training),
                    E_i_list_sub[layer - 1],
                )
                G_i_list_sub[layer] = torch.spmm(
                    sparse_dropout(A_sub_bip, self.dropout, self.training).transpose(
                        0, 1
                    ),
                    E_u_list_sub[layer - 1],
                )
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
                E_u_list_sub[layer] = G_u_list_sub[layer]
                E_i_list_sub[layer] = G_i_list_sub[layer]
            del Z1_cpu, Z2_cpu
            Z_u_norm_1 = sum(Z_u_list_sub1)
            Z_i_norm_1 = sum(Z_i_list_sub1)
            Z_u_norm_2 = sum(Z_u_list_sub2)
            Z_i_norm_2 = sum(Z_i_list_sub2)
            E_u_norm = sum(E_u_list_sub)
            E_i_norm = sum(E_i_list_sub)
            uids = torch.arange(num_u_sub, device=self.device).long()
            assert pos.numel() > 0 and neg.numel() > 0
            iids = torch.cat([pos, neg], dim=0)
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
            if getattr(self, "record_diagnostics", False):
                from experiment_audit import alignment_diagnostics

                self.diagnostics = alignment_diagnostics(
                    Z_u_norm_1, E_u_norm, logits_u1, self.temp
                )
            loss_s1 = -pos_score + neg_score
            logits_u2 = Z_u_norm_2[uids] @ E_u_norm.T / self.temp
            logits_i2 = Z_i_norm_2[iids] @ E_i_norm.T / self.temp
            neg_score = torch.logsumexp(logits_u2, dim=1).mean()
            neg_score += torch.logsumexp(logits_i2, dim=1).mean()
            pos_score = (
                torch.clamp(
                    (Z_u_norm_2[uids] * E_u_norm[uids]).sum(1) / self.temp, -5.0, 5.0
                ).mean()
                + torch.clamp(
                    (Z_i_norm_2[iids] * E_i_norm[iids]).sum(1) / self.temp, -5.0, 5.0
                ).mean()
            )
            loss_s = self.lambda_1 * loss_s1
            u_emb = E_u_norm[uids]
            pos_emb = E_i_norm[pos]
            neg_emb = E_i_norm[neg]
            pos_scores = (u_emb * pos_emb).sum(-1)
            neg_scores = (u_emb * neg_emb).sum(-1)
            loss_r = -(pos_scores - neg_scores).sigmoid().log().mean()
            u_emb_high = torch.cat([Z_u_norm_1[uids], Z_u_norm_2[uids]], dim=1)
            pos_emb_high = torch.cat([Z_i_norm_1[pos], Z_i_norm_2[pos]], dim=1)
            neg_emb_high = torch.cat([Z_i_norm_1[neg], Z_i_norm_2[neg]], dim=1)
            pos_scores_high = (u_emb_high * pos_emb_high).sum(-1)
            neg_scores_high = (u_emb_high * neg_emb_high).sum(-1)
            loss_r_high = -(pos_scores_high - neg_scores_high).sigmoid().log().mean()
            loss_r = loss_r + loss_r_high
            loss_reg = 0
            for param in self.parameters():
                loss_reg += param.norm(2).square()
            loss_reg *= self.lambda_3
            loss = loss_r + loss_s
            metrics = {
                "loss": loss.item(),
                "loss_r": loss_r.item(),
                "loss_s": loss_s.item(),
                "s1": loss_s1.item(),
            }
            if getattr(self, "record_diagnostics", False):
                self.diagnostic_losses = (loss_r, loss_s)
            return (loss, loss_r, loss_s)
