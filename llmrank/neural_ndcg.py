"""Deterministic NeuralSort relaxation with Sinkhorn-normalized linear DCG."""

import torch


def neural_ndcg(scores, labels, *, temperature=1., sinkhorn_iterations=50,
                epsilon=1e-10, tolerance=1e-6, k=None):
    if (scores.ndim != 2 or scores.shape != labels.shape or not scores.numel()
            or temperature <= 0 or sinkhorn_iterations < 1):
        raise ValueError("Nonempty aligned lists and positive sorting settings required")
    labels = labels.to(device=scores.device, dtype=scores.dtype)
    padding = labels.eq(-1)
    values = scores.masked_fill(padding, 0.)
    n = scores.shape[1]
    ranks = torch.arange(n, device=scores.device, dtype=scores.dtype)
    length = (~padding).sum(1, keepdim=True)
    rank_scale = (length - 1 - 2 * ranks).masked_fill(ranks >= length, 0.)
    distance = (values.unsqueeze(2) - values.unsqueeze(1)).abs()
    blocked = padding.unsqueeze(2) | padding.unsqueeze(1)
    both = padding.unsqueeze(2) & padding.unsqueeze(1)
    penalty = distance.masked_fill(blocked, 0.).sum(2)
    logits = rank_scale.unsqueeze(2) * values.unsqueeze(1) - penalty.unsqueeze(1)
    logits = logits.masked_fill(blocked, -torch.inf).masked_fill(both, 1.)
    permutation = (logits / temperature).softmax(-1)
    permutation = permutation.masked_fill(blocked, 0.).masked_fill(both, 1.)
    for _ in range(sinkhorn_iterations):
        permutation = permutation / permutation.sum(1, keepdim=True).clamp_min(epsilon)
        permutation = permutation / permutation.sum(2, keepdim=True).clamp_min(epsilon)
        if ((permutation.sum(1) - 1).abs().max() < tolerance
                and (permutation.sum(2) - 1).abs().max() < tolerance):
            break
    permutation = permutation.masked_fill(blocked, 0.)
    gains = labels.masked_fill(padding, 0.)
    discount = 1 / torch.log2(ranks + 2)
    cutoff = n if k is None else min(k, n)
    ideal = (gains.sort(descending=True).values * discount)[:, :cutoff].sum(1)
    relaxed = ((permutation @ gains.unsqueeze(2)).squeeze(2) * discount)[:, :cutoff].sum(1)
    valid = ideal > 0
    if not valid.any():
        return scores.sum() * 0.
    return -(relaxed[valid] / (ideal[valid] + epsilon)).mean()
