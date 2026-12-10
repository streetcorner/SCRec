"""Scores the full item catalog and selects checkpoints by validation Recall@20."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

NAMES = ["recall@20", "ndcg@20", "recall@40", "ndcg@40"]


def write_json(path, value):
    """Publishes a complete JSON record by renaming a sibling temporary file."""
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def labels_from(matrix):
    """Collects each user's relevant item IDs in the original user order."""
    csr = matrix.tocsr()
    return [
        csr.indices[csr.indptr[u] : csr.indptr[u + 1]].tolist()
        for u in range(csr.shape[0])
    ]


def per_user_metrics(predictions, labels):
    """Computes recall and NDCG at 20 and 40 for users with held-out items."""
    discounts = 1 / np.log2(np.arange(40) + 2)
    values = []
    for prediction, truth in zip(predictions, labels):
        assert len(truth) > 0
        hit = np.isin(prediction, truth)
        row = []
        for k in [20, 40]:
            # Ideal DCG places all relevant items first, up to the cutoff.
            row.extend(
                [
                    hit[:k].sum() / len(truth),
                    np.dot(hit[:k], discounts[:k])
                    / discounts[: min(k, len(truth))].sum(),
                ]
            )
        values.append(row)
    return np.asarray(values, dtype=np.float64)


def evaluate(model, labels, args, device, mask, verify_forward=False):
    """Ranks unseen items and returns both user-macro and per-user results."""
    model.eval()
    users = np.asarray([u for u, t in enumerate(labels) if t], dtype=np.int64)
    assert len(users)
    rows = []
    recommendations = []
    with torch.no_grad():
        # Cross-check the first batch against forward() on validation epoch
        # zero.
        if verify_forward:
            first = torch.tensor(users[: args.batch_user], device=device)
            reference = model(first, None, None, None, None, None, None, None, True)[:, :40]
        else:
            model.encode_catalog()
        assert torch.isfinite(model.E_u).all() and torch.isfinite(model.E_i).all()
        for start in range(0, len(users), args.batch_user):
            ids = users[start : start + args.batch_user]
            uid = torch.tensor(ids, device=device)
            scores = model.E_u[uid] @ model.E_i.T
            # The mask covers training interactions, including validation after
            # refit.
            seen = torch.as_tensor(mask[ids].toarray(), device=device, dtype=torch.bool)
            scores.masked_fill_(seen, float("-inf"))
            top = scores.argsort(descending=True)[:, :40]
            if start == 0 and verify_forward:
                assert torch.equal(reference, top), (
                    "Evaluation differs from unchanged model.forward"
                )
            top = top.cpu().numpy()
            selected_mask = mask[ids[:, None], top]
            masked_count = (
                selected_mask.count_nonzero()
                if hasattr(selected_mask, "count_nonzero")
                else np.count_nonzero(selected_mask)
            )
            assert masked_count == 0, "A masked interaction was recommended"
            rows.append(per_user_metrics(top, [labels[u] for u in ids]))
            recommendations.append(top)
    # Each eligible user contributes equal weight, regardless of interaction
    # count.
    values = np.concatenate(rows)
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1 + 1e-12)).all()
    return (
        {
            "metrics": dict(zip(NAMES, values.mean(0).tolist())),
            "eligible_users": len(users),
        },
        users,
        values,
        np.concatenate(recommendations),
    )


def checkpoint_is_better(candidate, incumbent):
    """Keeps the earliest epoch when validation recall ties."""
    return (
        incumbent is None
        or candidate["metrics"]["recall@20"] > incumbent["metrics"]["recall@20"]
    )


def validation_step(model, labels, args, device, epoch):
    """Records each validation epoch and saves rankings for the best checkpoint."""
    assert not Path("SELECTION_LOCKED.json").exists()
    result, users, values, top = evaluate(
        model, labels, args, device, model.train_csr, verify_forward=epoch == 0
    )
    result.update(
        dataset=args.data,
        seed=args.seed,
        epoch=epoch,
        evaluation_split="validation",
        aggregation="user macro over users with validation interactions",
        test_loaded=False,
    )
    with open("validation_history.jsonl", "a") as stream:
        stream.write(json.dumps(result) + "\n")
    prior = (
        json.loads(Path("best_validation.json").read_text())
        if Path("best_validation.json").exists()
        else None
    )
    # Bind the winning metrics and recommendations to the exact saved weights.
    if checkpoint_is_better(result, prior):
        checkpoint = {
            "model": {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            },
            "epoch": epoch,
            "config": vars(args),
            "selection_metric": "validation recall@20",
        }
        assert all((torch.isfinite(v).all() for v in checkpoint["model"].values()))
        torch.save(checkpoint, "best_checkpoint.tmp")
        Path("best_checkpoint.tmp").replace("best_checkpoint.pt")
        result["checkpoint_sha256"] = fingerprint("best_checkpoint.pt")
        np.savez_compressed(
            "best_validation_users.npz",
            user_id=users,
            metrics=values,
            metric_names=np.array(NAMES),
            top40=top,
        )
        write_json("best_validation.json", result)
    print("VALIDATION_ONLY", json.dumps(result), flush=True)
    model.train()
