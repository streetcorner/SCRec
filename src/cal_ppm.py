"""Interaction augmentation and first/second-order sparse HiPPR operators."""

import os.path as osp
import random
from collections import defaultdict

import networkx as nx
import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix, lil_matrix
from torch_geometric.data import Data
from torch_geometric.utils import is_undirected, to_undirected
from torch_sparse import SparseTensor
from tqdm import tqdm

from parallel_push import iter_parallel


def construct_full_graph(adj, graph_path):
    print("Constructing item and user co-occurrence graphs...")
    item_threshold = 3
    user_threshold = 3
    num_users, num_items = adj.shape
    user_item_dict = defaultdict(set)
    item_user_dict = defaultdict(set)
    item_cooccur = defaultdict(int)
    user_cooccur = defaultdict(int)
    for user, item in zip(adj.row, adj.col):
        user_item_dict[user].add(item)
        item_user_dict[item].add(user)
    for items in user_item_dict.values():
        items = list(items)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i] < items[j]:
                    item_cooccur[items[i], items[j]] += 1
                else:
                    item_cooccur[items[j], items[i]] += 1
    print(f"Item co-occurrence graph has {len(item_cooccur)} edges.")
    for users in item_user_dict.values():
        users = list(users)
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                if users[i] < users[j]:
                    user_cooccur[users[i], users[j]] += 1
                else:
                    user_cooccur[users[j], users[i]] += 1
    print(f"User co-occurrence graph has {len(user_cooccur)} edges.")
    adj_item = lil_matrix((num_items, num_items))
    adj_user = lil_matrix((num_users, num_users))
    for user, items in user_item_dict.items():
        items = list(items)
        pairs = [
            ((items[i], items[j]), item_cooccur[items[i], items[j]])
            for i in range(len(items))
            for j in range(i + 1, len(items))
            if item_cooccur[items[i], items[j]] >= item_threshold
        ]
        if not pairs:
            continue
        top_k = max(1, int(len(pairs) * 0.01))
        top_pairs = random.sample(pairs, top_k)
        for (a, b), w in top_pairs:
            adj_item[a, b] = w
    adj_item = adj_item.tocoo()
    print("Item co-occurrence graph:")
    print(f"  Number of edges: {adj_item.nnz}")
    print(f"  Number of edges   : {adj_item.nnz}")
    print(
        f"  Min edge weight   : {(adj_item.data.min() if adj_item.nnz > 0 else 'N/A')}"
    )
    print(
        f"  Max edge weight   : {(adj_item.data.max() if adj_item.nnz > 0 else 'N/A')}"
    )
    print(
        f"  Avg edge weight   : {(adj_item.data.mean() if adj_item.nnz > 0 else 'N/A')}"
    )
    for item, users in item_user_dict.items():
        users = list(users)
        pairs = [
            ((users[i], users[j]), user_cooccur[users[i], users[j]])
            for i in range(len(users))
            for j in range(i + 1, len(users))
            if user_cooccur[users[i], users[j]] > user_threshold
        ]
        if not pairs:
            continue
        top_k = max(1, int(len(pairs) * 0.01))
        top_pairs = random.sample(pairs, top_k)
        for (a, b), w in top_pairs:
            adj_user[a, b] = w
    adj_user = adj_user.tocoo()
    print("User co-occurrence graph:")
    print(f"  Number of edges: {adj_user.nnz}")
    print(f"  Min edge weight: {(adj_user.data.min() if adj_user.nnz > 0 else 'N/A')}")
    print(
        f"  Max edge weight   : {(adj_user.data.max() if adj_user.nnz > 0 else 'N/A')}"
    )
    print(
        f"  Avg edge weight   : {(adj_user.data.mean() if adj_user.nnz > 0 else 'N/A')}"
    )
    num_users, num_items = adj.shape
    row_ug = adj.row
    col_ug = adj.col + num_users
    row_ii = adj_item.row + num_users
    col_ii = adj_item.col + num_users
    row_uu = adj_user.row
    col_uu = adj_user.col
    all_row = np.concatenate([row_ug, row_ii, row_uu])
    all_col = np.concatenate([col_ug, col_ii, col_uu])
    all_data = np.concatenate([adj.data, adj_item.data, adj_user.data])
    total_nodes = num_users + num_items
    adj_full = coo_matrix(
        (all_data, (all_row, all_col)), shape=(total_nodes, total_nodes)
    )
    edge_index = torch.tensor(np.vstack([adj_full.row, adj_full.col]), dtype=torch.long)
    edge_attr = torch.tensor(adj_full.data)
    data = Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=adj_full.shape[0])
    torch.save(data, graph_path)
    print("Graph data saved to:", graph_path)
    return data


def cal_ppm(data, adj, ppm_path, args):
    if osp.exists(ppm_path):
        PPM = torch.load(ppm_path)
        print(" ppm_path:", ppm_path)
        print(" PPM=", PPM)
        if len(PPM) >= args.order:
            return PPM
    print("is_undirected", is_undirected(data.edge_index))
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    print(
        "After transformation, it becomes an undirected graph:",
        is_undirected(data.edge_index),
    )
    print("Preparing parameters for calucating ppr matix...")
    order = args.order
    row, col, temp, adj_matrix_csr, data_values, clique = ({}, {}, {}, {}, {}, {})
    cliqueNum = [0] * (args.order + 1)
    for i in range(1, args.order + 1):
        row[i], col[i], clique[i] = ([], [], [])
        temp[i] = np.ones(i + 1, dtype=int)
    print("is_undirected", is_undirected(data.edge_index))
    row[1] = data.edge_index[0].numpy()
    col[1] = data.edge_index[1].numpy()
    edges = list(zip(row[1], col[1]))
    cliqueNum[0] = data.num_nodes
    cliqueNum[1] = len(edges)
    print("Number of edges1:", len(edges))
    if order > 1:
        G = nx.Graph()
        print("data.num_nodes", data.num_nodes)
        G.add_nodes_from(range(data.num_nodes))
        G.add_edges_from(data.edge_index.numpy().transpose())
        itClique = nx.enumerate_all_cliques(G)
        nextClique = next(itClique)
        while len(nextClique) <= 2:
            nextClique = next(itClique)
        print("输出第一个三角形nextClique=", nextClique)
        while len(nextClique) <= order + 1:
            tmp_order = len(nextClique) - 1
            clique[tmp_order].append(nextClique)
            row[tmp_order].extend(nextClique)
            col[tmp_order].extend(cliqueNum[tmp_order] * temp[tmp_order])
            cliqueNum[tmp_order] += 1
            try:
                nextClique = next(itClique)
            except StopIteration:
                break
    print("cliqueNum", cliqueNum)
    for i in range(1, args.order + 1):
        data_values[i] = np.ones(len(row[i]))
        if i == 1:
            adj_matrix_csr[i] = csr_matrix(
                (data_values[i], (row[i], col[i])), shape=(cliqueNum[0], cliqueNum[0])
            )
        else:
            adj_matrix_csr[i] = csr_matrix(
                (data_values[i], (row[i], col[i])), shape=(cliqueNum[0], cliqueNum[i])
            )
    print("--------------------------------------------------------------")
    print("Calucating adj_matrix_csr of every order...")
    print("Calucating ppr matix...")
    print(ppm_path)
    alpha = args.alphappr
    eps = args.eps
    node_id = 0
    all_nonzero_values, all_col_indices, all_row_indices = ({}, {}, {})
    for i in range(1, order + 1):
        all_nonzero_values[i], all_col_indices[i], all_row_indices[i] = ([], [], [])
    for node, ppr in tqdm(
        iter_parallel(adj_matrix_csr, cliqueNum, eps, alpha, order, args.workers),
        total=cliqueNum[0],
    ):
        for i in range(1, order + 1):
            if sum(ppr[i]) == 0:
                break
            ppr[i] = torch.tensor(ppr[i])
            nonzero_mask = ppr[i] > 0
            num_nonzero = nonzero_mask.sum().item()
            num_zero = ppr[i].numel() - num_nonzero
            min_val, max_val = (
                ppr[i][nonzero_mask].min().item(),
                ppr[i][nonzero_mask].max().item(),
            )
            threshold = (
                0.0001
                if args.pruning == "absolute"
                else torch.quantile(ppr[i][nonzero_mask].float(), 0.9)
            )
            num_effective = (ppr[i] > threshold).sum().item()
            ppr[i] = ppr[i].where(
                ppr[i] > threshold, torch.tensor(0.0, dtype=ppr[i].dtype)
            )
            col_indices = torch.nonzero(ppr[i] > 0).squeeze()
            nonzero_values = ppr[i][col_indices]
            row_indices = torch.full_like(col_indices, node)
            if nonzero_values.dim() == 0:
                nonzero_values = nonzero_values.unsqueeze(0)
            if col_indices.dim() == 0:
                col_indices = col_indices.unsqueeze(0)
            if row_indices.dim() == 0:
                row_indices = row_indices.unsqueeze(0)
            all_nonzero_values[i].append(nonzero_values)
            all_col_indices[i].append(col_indices)
            all_row_indices[i].append(row_indices)
    PPM = {}
    for i in range(1, order + 1):
        if not all_nonzero_values[i]:
            print(f"Warning: No nonzero values for order {i}")
            continue
        cur_all_nonzero_values = torch.cat(all_nonzero_values[i])
        cur_all_col_indices = torch.cat(all_col_indices[i])
        cur_all_row_indices = torch.cat(all_row_indices[i])
        cur_coo_indices = torch.stack([cur_all_row_indices, cur_all_col_indices], dim=0)
        size = torch.Size([cliqueNum[0], cliqueNum[0]])
        ppm_coo = torch.sparse_coo_tensor(cur_coo_indices, cur_all_nonzero_values, size)
        PPM[i] = SparseTensor.from_torch_sparse_coo_tensor(ppm_coo)
    torch.save(PPM, ppm_path)
    print("ppm_path=", ppm_path)
    print(f"PPM={PPM!r}")
    return PPM
