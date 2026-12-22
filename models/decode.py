"""Entropic optimal transport balanced decoding via log-domain Sinkhorn iterations.

Under class-balanced FFCAC evaluation (e.g., 100 queries per seen class), unconstrained
argmax decoding systematically over-predicts novel classes. Log-domain Sinkhorn enforces
uniform column marginals (target = N / C) while preserving confident assignments.
"""
import math

import torch


@torch.no_grad()
def balanced_decode(scores, temperature=0.15, iters=30, target=None, return_log_plan=False):
    """Assign queries to classes under a balanced marginal constraint.

    Args:
        scores: ``(N, C)`` similarity score matrix (higher is closer).
        temperature: Entropic regularization temperature (``epsilon``).
            Values in ``[0.05, 0.50]`` form a wide stability plateau.
        iters: Number of log-domain Sinkhorn alternating updates.
        target: Expected count per class. Defaults to ``N / C``.
        return_log_plan: If ``True``, also return the ``(N, C)`` log transport plan.

    Returns:
        ``(N,)`` predicted class indices, or ``(pred, log_plan)``.
    """
    n, c = scores.shape
    if temperature <= 0 or n < c:
        pred = scores.argmax(dim=1)
        return (pred, scores) if return_log_plan else pred

    if target is None:
        target = float(n) / float(c)

    lp = scores / temperature
    lp = lp - lp.logsumexp(dim=1, keepdim=True)

    log_mu = torch.full(
        (c,), math.log(max(float(target), 1e-12)), device=scores.device, dtype=scores.dtype
    )
    for _ in range(int(iters)):
        col = lp.logsumexp(dim=0, keepdim=True)
        col = torch.where(torch.isfinite(col), col, torch.zeros_like(col))
        lp = lp - col + log_mu.unsqueeze(0)
        lp = lp - lp.logsumexp(dim=1, keepdim=True)

    pred = lp.argmax(dim=1)
    return (pred, lp) if return_log_plan else pred
