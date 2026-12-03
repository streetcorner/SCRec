"""Hash the shape and ordered binary interactions across SciPy serialization formats."""

import hashlib

import numpy as np


def matrix_digest(matrix):
    edges = matrix.tocoo()
    if not np.all(edges.data == 1):
        raise ValueError("Expected a binary interaction matrix")
    digest = hashlib.sha256()
    for field in (edges.shape, edges.row, edges.col):
        digest.update(np.asarray(field, dtype="<i8").tobytes())
    return digest.hexdigest()
