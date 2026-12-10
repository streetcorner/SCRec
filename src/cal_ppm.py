"""Builds the augmented interaction graph and its sparse HiPPR operators.

Order one uses the graph adjacency. Order two uses incidence between vertices
and triangles enumerated on the same graph.
"""

import os.path as osp
import random
from collections import defaultdict

import networkx as nx
import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix, lil_matrix
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from torch_sparse import SparseTensor
from tqdm import tqdm

from parallel_push import iter_parallel


def construct_full_graph(adj, graph_path):
    """Samples same-type co-occurrences and adds them to the user-item edges."""
    print("Constructing item and user co-occurrence graphs...")
    item_threshold = 3
    user_threshold = 3
    num_users, num_items = adj.shape
    user_item_dict = defaultdict(set)
    item_user_dict = defaultdict(set)
    item_cooccur = defaultdict(int)
    user_cooccur = defaultdict(int)
    # Count unordered pairs within user histories and within item audiences.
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
    print(f"Item pairs before thresholding: {len(item_cooccur)}")
    for users in item_user_dict.values():
        users = list(users)
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                if users[i] < users[j]:
                    user_cooccur[users[i], users[j]] += 1
                else:
                    user_cooccur[users[j], users[i]] += 1
    print(f"User pairs before thresholding: {len(user_cooccur)}")
    adj_item = lil_matrix((num_items, num_items))
    adj_user = lil_matrix((num_users, num_users))
    # Sampling depends on neighborhood iteration order. Keep it stable for a
    # fixed seed.
    for items in user_item_dict.values():
        items = list(items)
        pairs = [
            ((items[i], items[j]), item_cooccur[items[i], items[j]])
            for i in range(len(items))
            for j in range(i + 1, len(items))
            if item_cooccur[items[i], items[j]] >= item_threshold
        ]
        if not pairs:
            continue
        sample_size = max(1, int(len(pairs) * 0.01))
        sampled_pairs = random.sample(pairs, sample_size)
        for (a, b), w in sampled_pairs:
            adj_item[a, b] = w
    adj_item = adj_item.tocoo()
    print("Item co-occurrence graph:")
    print(f"  Number of edges: {adj_item.nnz}")
    print(
        f"  Min edge weight   : {(adj_item.data.min() if adj_item.nnz > 0 else 'N/A')}"
    )
    print(
        f"  Max edge weight   : {(adj_item.data.max() if adj_item.nnz > 0 else 'N/A')}"
    )
    print(
        f"  Avg edge weight   : {(adj_item.data.mean() if adj_item.nnz > 0 else 'N/A')}"
    )
    # A user pair must exceed the threshold, while an item pair may equal it.
    for users in item_user_dict.values():
        users = list(users)
        pairs = [
            ((users[i], users[j]), user_cooccur[users[i], users[j]])
            for i in range(len(users))
            for j in range(i + 1, len(users))
            if user_cooccur[users[i], users[j]] > user_threshold
        ]
        if not pairs:
            continue
        sample_size = max(1, int(len(pairs) * 0.01))
        sampled_pairs = random.sample(pairs, sample_size)
        for (a, b), w in sampled_pairs:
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
    # Offset item IDs so all three edge types share one vertex space.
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
    """Loads or computes one sparse vertex-to-vertex operator per order.

    Args:
        data: The augmented graph, with global IDs for users and items.
        adj: Original interaction matrix, retained for existing callers.
        ppm_path: Cache file for this graph and operator configuration.
        args: Order, restart probability, tolerance, pruning rule and worker count.

    Returns:
        A mapping from order to a sparse matrix of pruned diffusion weights.
    """
    if osp.exists(ppm_path):
        PPM = torch.load(ppm_path)
        if len(PPM) >= args.order:
            print(f"Loaded HiPPR operators from {ppm_path}")
            return PPM
    # Walks can follow either direction of each augmented edge.
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    order = args.order
    row, col, adj_matrix_csr = {}, {}, {}
    cliqueNum = [0] * (args.order + 1)
    for i in range(2, order + 1):
        row[i], col[i] = [], []
    row[1] = data.edge_index[0].numpy()
    col[1] = data.edge_index[1].numpy()
    cliqueNum[0] = data.num_nodes
    cliqueNum[1] = len(row[1])
    if order > 1:
        # Enumeration order determines each simplex's column in the incidence
        # matrix.
        G = nx.Graph()
        G.add_nodes_from(range(data.num_nodes))
        G.add_edges_from(data.edge_index.numpy().transpose())
        itClique = nx.enumerate_all_cliques(G)
        nextClique = next(itClique)
        while len(nextClique) <= 2:
            nextClique = next(itClique)
        while len(nextClique) <= order + 1:
            tmp_order = len(nextClique) - 1
            row[tmp_order].extend(nextClique)
            col[tmp_order].extend([cliqueNum[tmp_order]] * len(nextClique))
            cliqueNum[tmp_order] += 1
            try:
                nextClique = next(itClique)
            except StopIteration:
                break
    print(f"Graph has {cliqueNum[0]} vertices and {cliqueNum[1]} directed edge entries.")
    if order > 1:
        print(f"Triangle count: {cliqueNum[2]}")
    # Edges connect vertices directly. Triangle columns encode incidence.
    for i in range(1, order + 1):
        columns = cliqueNum[0] if i == 1 else cliqueNum[i]
        adj_matrix_csr[i] = csr_matrix(
            (np.ones(len(row[i])), (row[i], col[i])), shape=(cliqueNum[0], columns)
        )
    print("Computing HiPPR operators...")
    alpha = args.alphappr
    eps = args.eps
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
            # Gowalla sets its threshold from positive weights in each row.
            values = torch.as_tensor(ppr[i])
            threshold = (
                0.0001
                if args.pruning == "absolute"
                else torch.quantile(values[values > 0].float(), 0.9)
            )
            # Preserve the original weights and strict cutoff, including at
            # ties.
            col_indices = torch.nonzero(values > threshold, as_tuple=True)[0]
            nonzero_values = values[col_indices]
            row_indices = torch.full_like(col_indices, node)
            all_nonzero_values[i].append(nonzero_values)
            all_col_indices[i].append(col_indices)
            all_row_indices[i].append(row_indices)
    # Store each order separately so training can take matching sampled
    # subgraphs.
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
    print(f"Saved HiPPR operators to {ppm_path}")
    return PPM
