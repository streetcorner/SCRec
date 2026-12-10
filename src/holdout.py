"""Derives the Gowalla and Tmall validation splits from their training interactions."""

import numpy as np
from scipy.sparse import coo_matrix


def holdout(original, seed):
    """Holds out 2/9 of the interactions while preserving user and item support."""
    original = original.tocsr(copy=True)
    original.sort_indices()
    coo = original.tocoo()
    rng = np.random.default_rng(seed)
    # Reserve one interaction for every previously supported user and item.
    protected = np.zeros(coo.nnz, dtype=bool)
    for user in range(original.shape[0]):
        lo, hi = original.indptr[user : user + 2]
        if hi > lo:
            protected[rng.integers(lo, hi)] = True
    # Protect any item left uncovered by the per-user reservations.
    order = np.argsort(coo.col, kind="stable")
    counts = np.bincount(coo.col, minlength=original.shape[1])
    offsets = np.r_[0, np.cumsum(counts)]
    for item, count in enumerate(counts):
        if count:
            indices = order[offsets[item] : offsets[item + 1]]
            if not protected[indices].any():
                protected[rng.choice(indices)] = True
    # Cap each user's quota by the number of unprotected interactions.
    target = int(np.floor(coo.nnz * 2 / 9 + 0.5))
    degree = np.diff(original.indptr)
    capacity = np.bincount(coo.row[~protected], minlength=original.shape[0])
    ideal = degree * 2 / 9
    quotas = np.minimum(np.floor(ideal).astype(int), capacity)
    assert int(capacity.sum()) >= target
    # Largest-remainder allocation, deterministic random tie breaking.
    while quotas.sum() < target:
        eligible = np.flatnonzero(quotas < capacity)
        tie_order = rng.permutation(eligible)
        priority = tie_order[
            np.argsort(-(ideal[tie_order] - quotas[tie_order]), kind="stable")
        ]
        quotas[priority[: min(target - int(quotas.sum()), len(priority))]] += 1
    # Sample the allocated quota per user in the canonical interaction order.
    selected = np.zeros(coo.nnz, dtype=bool)
    for user, quota in enumerate(quotas):
        if quota:
            indices = np.arange(original.indptr[user], original.indptr[user + 1])
            candidates = indices[~protected[indices]]
            selected[rng.choice(candidates, int(quota), replace=False)] = True

    def part(mask):
        return coo_matrix(
            (coo.data[mask], (coo.row[mask], coo.col[mask])), shape=coo.shape
        )

    train, validation = part(~selected), part(selected)
    assert validation.nnz == target
    assert (train + validation != original).nnz == 0
    assert train.multiply(validation).nnz == 0
    assert np.all(np.asarray(train.sum(1)).ravel()[degree > 0] > 0)
    assert np.all(np.asarray(train.sum(0)).ravel()[counts > 0] > 0)
    return train, validation
