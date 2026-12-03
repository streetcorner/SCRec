"""Sparse operations used by the experimental encoder."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor


def scipy_sparse_mat_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape, dtype=torch.float)


def sparse_dropout(mat, dropout, training):
    if dropout == 0.0 or not training:
        return mat
    if isinstance(mat, SparseTensor):
        row, col, val = mat.coo()
        val = F.dropout(val, p=dropout, training=True)
        return SparseTensor(row=row, col=col, value=val, sparse_sizes=mat.sizes())
    if mat.layout == torch.sparse_coo:
        indices = mat.indices()
        values = nn.functional.dropout(mat.values(), p=dropout)
        size = mat.size()
        return torch.sparse.FloatTensor(indices, values, size)
    return mat


def spmm(sp, emb, device):
    sp = sp.coalesce()
    cols = sp.indices()[1]
    rows = sp.indices()[0]
    col_segs = emb[cols] * torch.unsqueeze(sp.values(), dim=1)
    result = torch.zeros((sp.shape[0], emb.shape[1])).to(device)
    result.index_add_(0, rows, col_segs)
    return result
