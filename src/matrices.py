"""Fingerprints ordered interaction matrices independently of the SciPy file format."""

import hashlib

import numpy as np


def matrix_digest(matrix):
    """Hashes the shape and ordered COO coordinates of a binary matrix."""
    edges = matrix.tocoo()
    if not np.all(edges.data == 1):
        raise ValueError("Expected a binary interaction matrix")
    # Signed little-endian 64-bit fields give the same byte layout across
    # platforms.
    digest = hashlib.sha256()
    for field in (edges.shape, edges.row, edges.col):
        digest.update(np.asarray(field, dtype="<i8").tobytes())
    return digest.hexdigest()
