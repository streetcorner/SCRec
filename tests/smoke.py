"""Exercises the public graph, validation and refit paths on a small CPU-friendly fixture."""

import json
import os
from pathlib import Path
import sys
import tempfile
import random
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, save_npz
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from run import launch
from cal_ppm import construct_full_graph, cal_ppm
from matrices import matrix_digest


def check_pair_threshold(tmp):
    """Test both sides with a single candidate, so sampling is deterministic."""
    for weight in (2, 3, 4):
        for side in ("user", "item"):
            block = np.zeros((9, weight))
            block[[1, 8], :] = 1
            adj = coo_matrix(block if side == "user" else block.T)
            graph = construct_full_graph(adj, tmp / f"{side}-{weight}.pt")
            offset = 0 if side == "user" else adj.shape[0]
            src, dst = graph.edge_index
            mask = (src == offset + 1) & (dst == offset + 8)
            assert graph.edge_attr[mask].tolist() == ([weight] if weight >= 3 else [])


def main():
    # Reserve distinct validation and test items for each user.
    rng = np.random.default_rng(42)
    users, items = 64, 96
    train_rows, train_cols, val_cols, test_cols = [], [], [], []
    for u in range(users):
        idx = rng.choice(items, 16, replace=False)
        train_rows.extend([u] * 14)
        train_cols.extend(idx[:14])
        val_cols.append(idx[14])
        test_cols.append(idx[15])

    def matrix(rows, cols):
        return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(users, items))

    train = matrix(train_rows, train_cols)
    val = matrix(np.arange(users), val_cols)
    test = matrix(np.arange(users), test_cols)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONHASHSEED="42",
    )
    # Use the Yelp model settings but train for a single epoch in each phase.
    args = json.loads((ROOT / "configs/yelp.json").read_text())
    for key in ("epochs", "dataset", "pruning"):
        args.pop(key)
    args.update(data="yelp", global_operator="p12", epoch=1)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        check_pair_threshold(tmp)
        save_npz(tmp / "validation.npz", val)
        save_npz(tmp / "test.npz", test)
        # Exercise both pruning rules and rebuild the graph after merging
        # validation.
        for phase, edges, pruning in [
            ("search", train, "quantile"),
            ("refit", (train + val).tocoo(), "absolute"),
        ]:
            random.seed(42)
            torch.manual_seed(42)
            graph = construct_full_graph(edges, tmp / f"{phase}-graph.pt")
            op = tmp / f"{phase}-operators.pt"
            values = cal_ppm(
                graph,
                edges,
                op,
                SimpleNamespace(
                    order=2, alphappr=0.15, eps=1e-8, pruning=pruning, workers=2
                ),
            )
            assert set(values) == {1, 2}
            inputs = tmp / f"{phase}.npz"
            save_npz(inputs, edges)
            settings = dict(
                phase=phase, args=args, training_matrix=str(inputs), operators=str(op)
            )
            # Supply only the label matrix that is visible in this phase.
            if phase == "search":
                settings["validation_matrix"] = str(tmp / "validation.npz")
            else:
                settings.update(
                    test_matrix=str(tmp / "test.npz"), test_sha256=matrix_digest(test)
                )
            out = tmp / phase
            try:
                assert launch(out, settings, env)
            except Exception:
                if (out / "training.log").exists():
                    print((out / "training.log").read_text(), flush=True)
                raise
            # Check the validation checkpoint or the refit's saved predictions.
            if phase == "search":
                assert (out / "best_checkpoint.pt").exists() and not (
                    out / "final_metrics.json"
                ).exists()
            else:
                with np.load(out / "per_user_test.npz") as predictions:
                    assert predictions["top40"].shape == (users, 40)
                    assert np.isfinite(predictions["metrics"]).all()
                    assert not np.asarray(
                        edges.tocsr()[
                            np.repeat(np.arange(users), 40),
                            predictions["top40"].ravel(),
                        ]
                    ).any()
    print("Graph preparation, search checkpoint and refit evaluation passed.")


if __name__ == "__main__":
    main()
