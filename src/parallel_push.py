"""Computes independent HiPPR source rows in a forked CPU worker pool.

Workers inherit read-only graph matrices and return results in source order.
"""

import multiprocessing as mp

from gen_ppr import power_push_sor

_STATE = None


def _row(node):
    matrices, counts, eps, alpha, order = _STATE
    return (
        node,
        power_push_sor(matrices, counts, node, eps, alpha, maxCliqueSize=order),
    )


def iter_parallel(matrices, counts, eps, alpha, order, workers):
    """Yields each vertex ID and its unpruned diffusion weights for every order."""
    global _STATE
    _STATE = (matrices, counts, eps, alpha, order)
    # Warm up the kernels before forking and cross-check the first result.
    expected = _row(0)
    with mp.get_context("fork").Pool(workers) as pool:
        for node, ppr in pool.imap(_row, range(counts[0]), chunksize=8):
            if node == 0:
                import numpy as np

                assert all((np.array_equal(ppr[k], expected[1][k]) for k in ppr))
            yield (node, ppr)
