"""Reconstructs and verifies the inputs for SCRec training and evaluation.

Run `python prepare.py DATASET` to populate the work directory. The
`--verify-only` option checks existing matrices against the published splits.
"""

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from scipy.sparse import load_npz, save_npz

from src.holdout import holdout
from src.matrices import matrix_digest

ROOT = Path(__file__).resolve().parent
DATASETS = ("yelp", "gowalla", "tmall")
LIGHTGCL = "https://raw.githubusercontent.com/HKUDS/LightGCL/5590453ad86782f58017e58d0b698d7f32175be3/data"
HCCF = "https://raw.githubusercontent.com/akaxlh/HCCF/44fd8198fe4104c88fb68ff5e64dc3244620aa2b/Data"
# Check each upstream artifact against its pinned checksum before deserializing
# it.
SOURCES = {
    "yelp": [
        (
            "yelp.rar",
            f"{HCCF}/yelp.rar",
            "3f55243be31bda48f95d0c0e104c4573ee353dd369cedf109043e87c06afa6a8",
        )
    ],
    "gowalla": [
        (
            "trnMat.pkl",
            f"{LIGHTGCL}/gowalla/trnMat.pkl",
            "2651044ffbbf8fcf5c97b9748f9a0e1c62035271c4722e07d9e9231a31aab01c",
        ),
        (
            "tstMat.pkl",
            f"{LIGHTGCL}/gowalla/tstMat.pkl",
            "ba8df5b8b658bf27b777e11976195e043844a0e78c508c71f4fc8a06ffd9527b",
        ),
    ],
    "tmall": [
        (
            "tmall.zip",
            f"{LIGHTGCL}/tmall.zip",
            "87661018c53db6e9dd425e3874ea219bd39989ac02b3db6dd2fcfdfcac6e80ad",
        )
    ],
}


def verify(folder, dataset):
    """Checks that every reconstructed split has its released interaction order."""
    expected = json.loads((ROOT / "configs/splits.json").read_text())[dataset]
    for name, digest in expected.items():
        matrix = load_npz(folder / f"{name}.npz")
        if matrix_digest(matrix) != digest:
            raise ValueError(f"{dataset}/{name}: unexpected interactions or ordering")
        print(f"{dataset}/{name}: {matrix.nnz:,} interactions, SHA-256 verified")


def fetch(folder, spec):
    """Returns a verified download, reusing the cached artifact when available."""
    name, url, digest = spec
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if not target.exists():
        # Keep partial downloads out of the cache if a request fails.
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with (
                urllib.request.urlopen(url, timeout=90) as source,
                temp.open("wb") as stream,
            ):
                shutil.copyfileobj(source, stream)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Download checksum mismatch for {url}")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected file at {target}. Expected SHA-256 {digest}.")
    return target


def rar_member(archive, member):
    """Reads one member of the Yelp archive using an installed RAR-capable tool."""
    for program in ("bsdtar", "unrar", "tar"):
        exe = shutil.which(program)
        if exe:
            args = (
                [exe, "p", "-inul", str(archive), member]
                if program == "unrar"
                else [exe, "-xOf", str(archive), member]
            )
            result = subprocess.run(
                args, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            if result.returncode == 0 and result.stdout:
                return result.stdout
    raise RuntimeError(
        "Install bsdtar (libarchive-tools) or unrar to read the Yelp archive."
    )


def prepare(dataset, work):
    """Builds train, validation, test and merged matrices for one benchmark."""
    target = work / "data" / dataset
    if target.is_dir():
        verify(target, dataset)
        return
    files = [fetch(work / "downloads" / dataset, spec) for spec in SOURCES[dataset]]
    # Yelp supplies validation labels. Gowalla and Tmall require a holdout.
    if dataset == "yelp":
        train, valid, test = [
            pickle.loads(rar_member(files[0], f"yelp/{n}Mat.pkl")).tocoo()
            for n in ("trn", "val", "tst")
        ]
    else:
        if dataset == "tmall":
            with zipfile.ZipFile(files[0]) as archive:
                original, test = [
                    pickle.loads(archive.read(f"tmall/{n}Mat.pkl")).tocoo()
                    for n in ("trn", "tst")
                ]
        else:
            original, test = [pickle.loads(path.read_bytes()).tocoo() for path in files]
        train, valid = holdout(original, 20261110)
    # Refitting assumes that train and validation are disjoint from the test
    # labels.
    if (
        train.shape != valid.shape
        or train.shape != test.shape
        or any(
            a.multiply(b).nnz for a, b in ((train, valid), (train, test), (valid, test))
        )
    ):
        raise ValueError("Split shapes or overlap check failed")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish the four matrices together after all their fingerprints match.
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        ready = Path(stage) / dataset
        ready.mkdir()
        for name, m in (
            ("train", train),
            ("validation", valid),
            ("test", test),
            ("merged", (train + valid).tocoo()),
        ):
            save_npz(ready / f"{name}.npz", m)
        verify(ready, dataset)
        ready.rename(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=(*DATASETS, "all"))
    cli.add_argument("--work-dir", type=Path, default=Path("work"))
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
        if args.verify_only:
            verify(args.work_dir / "data" / dataset, dataset)
        else:
            prepare(dataset, args.work_dir)
