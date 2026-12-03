"""First-batch alignment and gradient diagnostics."""

import json

import torch


def alignment_diagnostics(z, e, logits, temp):
    with torch.no_grad():
        positive = (z.detach() * e.detach()).sum(1) / temp
        n = len(positive)
        offdiag_mean = (logits.detach().sum() - positive.sum()) / max(1, n * n - n)
        return {
            "scope": "user alignment, first sampled batch of epoch",
            "anchors": n,
            "global_norm_mean": z.detach().norm(dim=1).mean().item(),
            "local_norm_mean": e.detach().norm(dim=1).mean().item(),
            "positive_logit_mean": positive.mean().item(),
            "positive_logit_min": positive.min().item(),
            "positive_logit_max": positive.max().item(),
            "positive_above_5_fraction": (positive > 5).float().mean().item(),
            "positive_below_minus5_fraction": (positive < -5).float().mean().item(),
            "off_diagonal_logit_mean": offdiag_mean.item(),
        }


def log_diagnostics(model, epoch, args):
    row = dict(model.diagnostics)
    row.update(
        epoch=epoch, seed=args.seed, dataset=args.data, operator=args.global_operator
    )
    params = [model.E_u_0, model.E_i_0]
    gradients = []
    for name, objective in zip(["bpr", "weighted_alignment"], model.diagnostic_losses):
        grads = torch.autograd.grad(
            objective, params, retain_graph=True, allow_unused=False
        )
        flat = torch.cat([g.detach().reshape(-1) for g in grads])
        row[name + "_gradient_norm"] = flat.norm().item()
        gradients.append(flat)
    denominator = gradients[0].norm() * gradients[1].norm()
    row["gradient_cosine"] = (
        gradients[0] @ gradients[1] / denominator.clamp_min(1e-30)
    ).item()
    with open("diagnostics.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del model.diagnostic_losses
    model.record_diagnostics = False
