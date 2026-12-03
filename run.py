"""Run validation search or refit a selected SCRec configuration on one GPU."""

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from scipy.sparse import load_npz

from prepare import DATASETS, ROOT, matrix_digest

GRID = list(itertools.product([0.01, 0.05], [0.10, 0.15], [0.0, 0.10]))


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


@contextmanager
def exclusive(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def operators(work, dataset, split, cfg, workers):
    import random
    from types import SimpleNamespace

    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from cal_ppm import cal_ppm, construct_full_graph

    matrix = load_npz(work / "data" / dataset / f"{split}.npz").tocoo()
    digest = matrix_digest(matrix)
    if digest != read(ROOT / "configs/splits.json")[dataset][split]:
        raise ValueError(f"Unexpected {dataset}/{split}. Run prepare.py --verify-only.")
    settings = dict(
        matrix=digest,
        order=cfg["order"],
        alpha=cfg["alphappr"],
        eps=cfg["eps"],
        pruning=cfg["pruning"],
        seed=42,
        eta=3,
        rho=0.01,
    )
    for name in ("cal_ppm.py", "gen_ppr.py", "parallel_push.py"):
        settings[name] = hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    cache = work / "graphs" / dataset / f"{split}-{key}"
    with exclusive(cache.with_suffix(".lock")):
        if not cache.exists():
            with tempfile.TemporaryDirectory(dir=cache.parent) as stage:
                ready = Path(stage) / "ready"
                ready.mkdir()
                random.seed(42)
                np.random.seed(42)
                torch.manual_seed(42)
                torch.set_num_threads(1)
                graph = construct_full_graph(matrix, ready / "graph.pt")
                ppr = cal_ppm(
                    graph,
                    matrix,
                    ready / "operators.pt",
                    SimpleNamespace(
                        order=cfg["order"],
                        alphappr=cfg["alphappr"],
                        eps=cfg["eps"],
                        pruning=cfg["pruning"],
                        workers=workers,
                    ),
                )
                if set(ppr) != {1, 2} or any(
                    tuple(v.sizes()) != (sum(matrix.shape),) * 2
                    or not torch.isfinite(v.storage.value()).all()
                    for v in ppr.values()
                ):
                    raise ValueError("Invalid HiPPR operators")
                write(ready / "manifest.json", settings)
                ready.rename(cache)
    return cache / "operators.pt"


def launch(folder, settings, env):
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "run.json", settings)
    with (folder / "training.log").open("w") as stream:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=1",
                str(ROOT / "src/train.py"),
                str(folder / "run.json"),
            ],
            cwd=folder,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        if settings["phase"] == "search" and "AssertionError: Nonfinite loss" in (
            folder / "training.log"
        ).read_text(errors="replace"):
            return False
        raise RuntimeError(f"Training failed. See {folder / 'training.log'}")
    return True


def run(args):
    work = args.work_dir.resolve()
    data = work / "data" / args.dataset
    cfg = read(ROOT / "configs" / f"{args.dataset}.json")
    if not data.is_dir():
        raise SystemExit(
            f"First run python prepare.py {args.dataset} --work-dir {work}"
        )
    phase = args.stage
    if args.selection and phase != "refit":
        raise ValueError("--selection applies to refit")
    if args.selection:
        selected = read(args.selection)
        if (
            selected["dataset"] != args.dataset
            or selected["split_sha256"]
            != read(ROOT / "configs/splits.json")[args.dataset]["train"]
        ):
            raise ValueError("Selection does not match this dataset and split")
        cfg.update({k: selected[k] for k in ("lambda1", "temp", "dropout", "epochs")})
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    output = (args.output or work / "runs" / args.dataset / phase).resolve()
    if output.exists():
        raise FileExistsError(
            f"Existing run at {output}. Choose a new --output directory."
        )
    env = os.environ.copy()
    env.update(
        PYTHONHASHSEED="42",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    split = "merged" if phase == "refit" else "train"
    label_name = "test" if phase == "refit" else "validation"
    # The train process reads test labels only after the refit checkpoint has been saved.
    if (
        phase != "refit"
        and matrix_digest(load_npz(data / "validation.npz"))
        != read(ROOT / "configs/splits.json")[args.dataset]["validation"]
    ):
        raise ValueError("Unexpected validation split")
    ops = operators(work, args.dataset, split, cfg, args.workers)
    settings = {
        "phase": "refit" if phase == "refit" else "search",
        "training_matrix": str(data / f"{split}.npz"),
        "operators": str(ops),
        label_name + "_matrix": str(data / f"{label_name}.npz"),
    }
    train_args = {
        k: v for k, v in cfg.items() if k not in ("dataset", "epochs", "pruning")
    }
    train_args.update(data=args.dataset, global_operator="p12", lambda3=1e-7)
    if phase == "refit":
        settings["test_sha256"] = read(ROOT / "configs/splits.json")[args.dataset][
            "test"
        ]
        train_args["epoch"] = cfg["epochs"]
        print(
            f"Refitting {args.dataset} for {cfg['epochs']} epochs. Output: {output}",
            flush=True,
        )
        launch(output, dict(settings, args=train_args), env)
        print((output / "final_metrics.json").read_text())
        return
    output.mkdir(parents=True, exist_ok=False)
    candidates = []
    trials = list(enumerate(GRID))
    if phase == "validate":
        preset = (cfg["lambda1"], cfg["temp"], cfg["dropout"])
        trials = [(GRID.index(preset), preset)]
    for index, (weight, temp, dropout) in trials:
        run_args = dict(
            train_args, epoch=100, lambda1=weight, temp=temp, dropout=dropout
        )
        trial = output / f"grid_{index:02d}"
        print(f"Validating grid candidate {index}: {trial}", flush=True)
        if launch(trial, dict(settings, args=run_args), env):
            best = read(trial / "best_validation.json")
            score = best["metrics"]["recall@20"]
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite validation score at {trial}")
            candidates.append(
                dict(
                    dataset=args.dataset,
                    grid_id=index,
                    lambda1=weight,
                    temp=temp,
                    dropout=dropout,
                    epochs=best["epoch"] + 1,
                    validation_recall20=score,
                    split_sha256=read(ROOT / "configs/splits.json")[args.dataset][
                        "train"
                    ],
                )
            )
    if not candidates:
        raise RuntimeError("No valid candidate")
    winner = min(
        candidates, key=lambda r: (-r["validation_recall20"], r["epochs"], r["grid_id"])
    )
    write(output / "selection.json", winner)
    print(json.dumps(winner, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument(
        "--stage", choices=["validate", "search", "refit"], default="refit"
    )
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="CPU processes for independent HiPPR rows",
    )
    parser.add_argument(
        "--selection", type=Path, help="Use selection.json from a fresh search"
    )
    parser.add_argument("--output", type=Path, help="New directory for this run")
    run(parser.parse_args())
