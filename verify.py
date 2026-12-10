"""Independently scores saved top-40 rankings against the reconstructed test split.

Run `python verify.py DATASET` after refitting to compare against the recorded
seed-42 reference. Only the predictions and split matrices are needed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from prepare import DATASETS, ROOT, verify


def check(dataset, data, rankings, atol):
    """Checks split identity, ranking validity and macro-averaged test metrics."""
    verify(data, dataset)
    test = load_npz(data / "test.npz").tocsr()
    seen = load_npz(data / "merged.npz").tocsr()
    reference = json.loads((ROOT / "configs/reference.json").read_text())[dataset]
    # The archive must have exactly one row per user with at least one test
    # item.
    eligible = np.flatnonzero(np.diff(test.indptr))
    with np.load(rankings, allow_pickle=False) as saved:
        users, top = saved["user_id"], saved["top40"]
        if (
            not np.array_equal(users, eligible)
            or top.shape != (len(users), 40)
            or top.dtype.kind not in "iu"
        ):
            raise ValueError("Unexpected user order, ranking shape or item type")
        if (
            top.min() < 0
            or top.max() >= test.shape[1]
            or np.any(np.diff(np.sort(top, axis=1), axis=1) == 0)
        ):
            raise ValueError("Invalid item IDs or duplicate recommendations")
        # Known interactions from either component of the refit split must be
        # masked.
        if np.any(np.asarray(seen[np.repeat(users, 40), top.ravel()])):
            raise ValueError(
                "Ranking contains known training or validation interactions"
            )
        hit = np.asarray(test[np.repeat(users, 40), top.ravel()]).reshape(top.shape) > 0
        # Gather all hits once, then score the two cutoffs independently.
        counts = np.diff(test.indptr)[users]
        discounts = 1 / np.log2(np.arange(40) + 2)
        ideal = np.cumsum(discounts)
        names, scores = [], []
        for k in (20, 40):
            scores.extend(
                [
                    hit[:, :k].sum(1) / counts,
                    (hit[:, :k] @ discounts[:k]) / ideal[np.minimum(counts, k) - 1],
                ]
            )
            names.extend([f"recall@{k}", f"ndcg@{k}"])
        # Recomputing the saved per-user scores has its own tight numerical
        # tolerance.
        scores = np.column_stack(scores)
        if list(saved["metric_names"]) != names or not np.allclose(
            scores, saved["metrics"], rtol=0, atol=1e-12
        ):
            raise ValueError("Stored per-user scores do not match the rankings")
    # The caller's tolerance applies to macro averages against the recorded run.
    observed = dict(zip(names, scores.mean(0)))
    for name, value in observed.items():
        print(
            f"{dataset} {name:9s} {value:.8f}   reference {reference['test'][name]:.8f}   delta {value - reference['test'][name]:+.8f}"
        )
    if (
        max(abs(value - reference["test"][key]) for key, value in observed.items())
        > atol
    ):
        raise SystemExit(
            f"At least one metric differs by more than the absolute tolerance {atol}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--rankings", type=Path, help="per_user_test.npz from run.py")
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-3,
        help="Maximum absolute difference per metric from the seed-42 refit "
        "recorded in configs/reference.json (default: %(default)s)",
    )
    args = parser.parse_args()
    check(
        args.dataset,
        args.work_dir / "data" / args.dataset,
        args.rankings
        or args.work_dir / "runs" / args.dataset / "refit/per_user_test.npz",
        args.atol,
    )
