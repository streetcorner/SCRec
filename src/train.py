"""Single-GPU training. The launcher supplies the phase-specific inputs."""

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from scipy.sparse import load_npz
from torch.nn.parallel import DistributedDataParallel as DDP
from torch_geometric.loader import NeighborSampler
from torch_geometric.utils import coalesce, to_undirected
from transformers import get_cosine_schedule_with_warmup

from evaluation import NAMES, evaluate, labels_from, validation_step, write_json
from experiment_audit import log_diagnostics
from matrices import matrix_digest
from model import simRec
from utils import scipy_sparse_mat_to_torch_sparse_tensor


def neg_sampling(u_sub_list, num_i_sub, sub_pos_i):
    neg = []
    for u in u_sub_list:
        neg_u = random.randrange(num_i_sub)
        while neg_u in sub_pos_i[u]:
            neg_u = random.randrange(num_i_sub)
        neg.append(neg_u)
    return torch.tensor(neg)


def main():
    run = json.loads(Path(sys.argv[1]).read_text())
    args = SimpleNamespace(**run["args"])
    phase = run["phase"]
    use_cuda = torch.cuda.is_available()
    dist.init_process_group(
        backend="nccl" if use_cuda else "gloo", init_method="env://"
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    print(f"Training on {device}")
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    print("EXPERIMENT_CONFIG", json.dumps(vars(args), sort_keys=True))
    with open("config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    d = args.d
    temp = args.temp
    batch_user = args.batch_user
    epoch_no = args.epoch
    lambda_1 = args.lambda1
    lambda_2 = args.lambda2
    lambda_3 = args.lambda3
    dropout = args.dropout
    lr = args.lr
    weight_decay = args.weight_decay
    print(
        "lambda_1:",
        lambda_1,
        "lambda_2:",
        lambda_2,
        "lambda_3:",
        lambda_3,
        "temp:",
        temp,
        "lr:",
        lr,
        "epoch_no:",
        epoch_no,
    )
    print(
        "global_operator:",
        args.global_operator,
        "weight_decay:",
        weight_decay,
        "seed:",
        args.seed + rank,
    )
    train = load_npz(run["training_matrix"]).tocoo()
    train_csr = (train != 0).astype(np.float32)
    ppm = torch.load(run["operators"], map_location="cpu", weights_only=False)
    if phase == "search":
        validation = load_npz(run["validation_matrix"]).tocoo()
    rowD = np.array(train.sum(1)).squeeze()
    colD = np.array(train.sum(0)).squeeze()
    for i in range(len(train.data)):
        train.data[i] = train.data[i] / pow(
            rowD[train.row[i]] * colD[train.col[i]], 0.5
        )
    train = train.tocoo()
    adj_norm = scipy_sparse_mat_to_torch_sparse_tensor(train).coalesce().to(device)
    print("Adj matrix normalized.")
    n_u = adj_norm.shape[0]
    n_i = adj_norm.shape[1]
    all_uids = torch.arange(n_u, dtype=torch.long)
    rows = torch.from_numpy(train.row).long()
    cols = torch.from_numpy(train.col).long() + n_u
    edge_index = torch.stack(
        [torch.cat([rows, cols], dim=0), torch.cat([cols, rows], dim=0)], dim=0
    )
    edge_index = to_undirected(edge_index, num_nodes=n_u + n_i)
    samp_sizes = [10, 5]
    node_idx = all_uids[rank::world_size]
    sampler = NeighborSampler(
        edge_index,
        sizes=samp_sizes,
        batch_size=batch_user,
        shuffle=False,
        num_workers=4,
        node_idx=node_idx,
    )
    print("Sampler set.")
    if phase == "search":
        validation_labels = labels_from(validation)
    model = simRec(n_u, n_i, d, ppm, train_csr, adj_norm, args, device)
    model.to(device)
    model = DDP(model, device_ids=[local_rank] if use_cuda else None)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=weight_decay, lr=lr)
    steps_per_epoch = len(sampler) * world_size
    total_training_steps = steps_per_epoch * 100
    warmup_steps = int(0.01 * total_training_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )
    if rank == 0:
        csv_path = "loss.csv"
        print("result in csv_path", csv_path)
        pd.DataFrame(
            columns=[
                "epoch",
                "loss",
                "loss_r",
                "loss_s",
                "recall@20",
                "ndcg@20",
                "recall@40",
                "ndcg@40",
            ]
        ).to_csv(csv_path, index=False)
    print("Into epoch...")
    for epoch in range(epoch_no):
        model.train()
        epoch_loss = epoch_loss_r = epoch_loss_s = 0
        batch_count = 0
        for batch_size, n_id, adjs in sampler:
            batch_count += 1
            num_sub_nodes = n_id.size(0)
            edge_sub_local1 = torch.cat([e for e, _, _ in adjs], dim=1)
            edge_sub_local2 = to_undirected(edge_sub_local1, num_nodes=num_sub_nodes)
            edge_sub_local = coalesce(edge_sub_local2, None, num_nodes=num_sub_nodes)
            row_local, col_local = edge_sub_local
            user_mask = n_id < n_u
            u_sub_global = n_id[user_mask]
            u_sub_local = user_mask.nonzero(as_tuple=True)[0]
            num_u_sub = len(u_sub_global)
            item_mask = n_id >= n_u
            i_sub_global = n_id[item_mask]
            i_sub_local = item_mask.nonzero(as_tuple=True)[0]
            num_i_sub = len(i_sub_global)
            glo2sub_i = {int(g): idx for idx, g in enumerate(i_sub_global.tolist())}
            glo2sub_u = {int(g): idx for idx, g in enumerate(u_sub_global.tolist())}
            bip_rows = []
            bip_cols = []
            seen = set()
            sub_pos_i = [[] for _ in range(num_u_sub)]
            row_global = n_id[row_local]
            col_global = n_id[col_local]
            for r, c in zip(row_global.tolist(), col_global.tolist()):
                if r < n_u and c >= n_u:
                    u_sub = glo2sub_u[r]
                    i_sub = glo2sub_i[c]
                elif r >= n_u and c < n_u:
                    u_sub = glo2sub_u[c]
                    i_sub = glo2sub_i[r]
                else:
                    continue
                edge = (u_sub, i_sub)
                if edge not in seen:
                    seen.add(edge)
                    bip_rows.append(u_sub)
                    bip_cols.append(i_sub)
                    sub_pos_i[u_sub].append(i_sub)
            edge_bip = torch.tensor([bip_rows, bip_cols], device=edge_sub_local.device)
            vals_bip = torch.ones(edge_bip.size(1), device=edge_sub_local.device)
            A_sub_bip = torch.sparse_coo_tensor(
                edge_bip, vals_bip, (num_u_sub, num_i_sub)
            ).coalesce()
            row_sums = torch.sparse.sum(A_sub_bip, dim=1).to_dense()
            col_sums = torch.sparse.sum(A_sub_bip, dim=0).to_dense()
            indices = A_sub_bip.indices()
            row_idx, col_idx = (indices[0], indices[1])
            vals_bip = A_sub_bip.values()
            norm_vals = vals_bip / torch.sqrt(row_sums[row_idx] * col_sums[col_idx])
            A_sub_bip_normalized = (
                torch.sparse_coo_tensor(edge_bip, norm_vals, (num_u_sub, num_i_sub))
                .coalesce()
                .to(device)
            )
            mask = torch.zeros(n_id.size(0), dtype=torch.bool)
            mask[u_sub_local] = True
            u_nodes = n_id[mask]
            i_nodes = n_id[~mask]
            n_id_reordered = torch.cat([u_nodes, i_nodes], dim=0)
            A_ppm1_sub, _ = model.module.ppm1.saint_subgraph(n_id_reordered)
            A_ppm1_sub = A_ppm1_sub.to(device)
            if args.global_operator == "p12":
                A_ppm2_sub, _ = model.module.ppm2.saint_subgraph(n_id_reordered)
                A_ppm2_sub = A_ppm2_sub.to(device)
            else:
                A_ppm2_sub = A_ppm1_sub
            u_sub_list = list(range(num_u_sub))
            i_sub_list = list(range(num_i_sub))
            pos = []
            for u in u_sub_list:
                candidates = sub_pos_i[u]
                if len(candidates) == 0:
                    fake_pos = random.choice(i_sub_list)
                    pos.append(fake_pos)
                else:
                    p = random.choice(candidates)
                    pos.append(p)
            neg = neg_sampling(u_sub_list, num_i_sub, sub_pos_i).to(device)
            pos = torch.tensor(pos).to(device)
            neg = neg.to(device)
            n_id = n_id.to(device)
            u_sub_global = u_sub_global.to(device)
            i_sub_global = i_sub_global.to(device)
            optimizer.zero_grad()
            model.module.record_diagnostics = batch_count == 1
            loss, loss_r, loss_s = model(
                n_id,
                A_sub_bip_normalized,
                A_ppm1_sub,
                A_ppm2_sub,
                u_sub_global,
                i_sub_global,
                pos,
                neg,
            )
            if batch_count == 1:
                log_diagnostics(model.module, epoch, args)
            assert (
                torch.isfinite(loss)
                and torch.isfinite(loss_r)
                and torch.isfinite(loss_s)
            ), "Nonfinite loss"
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            epoch_loss_r += loss_r.item()
            epoch_loss_s += loss_s.item()
        epoch_loss = torch.tensor(epoch_loss, device=device)
        epoch_loss_r = torch.tensor(epoch_loss_r, device=device)
        epoch_loss_s = torch.tensor(epoch_loss_s, device=device)
        dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(epoch_loss_r, op=dist.ReduceOp.SUM)
        dist.all_reduce(epoch_loss_s, op=dist.ReduceOp.SUM)
        total_batches = batch_count * world_size
        avg_loss = epoch_loss.item() / total_batches
        avg_loss_r = epoch_loss_r.item() / total_batches
        avg_loss_s = epoch_loss_s.item() / total_batches
        if rank == 0:
            print(
                f"Epoch {epoch} > loss={avg_loss:.4f},  loss_r={avg_loss_r:.4f},  loss_s={avg_loss_s:.4f}"
            )
            pd.DataFrame(
                [
                    {
                        "epoch": epoch,
                        "loss": avg_loss,
                        "loss_r": avg_loss_r,
                        "loss_s": avg_loss_s,
                        "recall@20": "",
                        "ndcg@20": "",
                        "recall@40": "",
                        "ndcg@40": "",
                    }
                ]
            ).to_csv(csv_path, mode="a", header=False, index=False)
        if phase == "search":
            validation_step(model.module, validation_labels, args, device, epoch)
    if phase == "refit":
        torch.save(
            {
                "model": model.module.state_dict(),
                "config": vars(args),
                "epochs": epoch_no,
            },
            "refit_checkpoint.pt",
        )
        test = load_npz(run["test_matrix"])
        if matrix_digest(test) != run["test_sha256"] or test.multiply(train_csr).nnz:
            raise ValueError("Unexpected or overlapping test interactions")
        result, users, values, top = evaluate(
            model.module, labels_from(test), args, device, train_csr
        )
        result.update(dataset=args.data, epochs=epoch_no, seed=args.seed)
        write_json("final_metrics.json", result)
        np.savez_compressed(
            "per_user_test.npz",
            user_id=users,
            metrics=values,
            metric_names=np.array(NAMES),
            top40=top,
        )
        print(json.dumps(result, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
