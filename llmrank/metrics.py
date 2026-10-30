"""Linear-gain ranking metrics and paired query bootstrap."""

import math

import numpy as np
from scipy.stats import ttest_rel


def ndcg(labels, scores, tie_positions, k=10, *, exclude_zero=False):
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    ties = np.asarray(tie_positions)
    if (labels.ndim != 1 or not len(labels) or scores.shape != labels.shape
            or ties.shape != labels.shape or len(set(ties)) != len(ties)
            or not np.isfinite(labels).all() or not np.isfinite(scores).all()
            or (labels < 0).any() or k < 1):
        raise ValueError("Finite aligned labels, scores and distinct tie positions required")
    def dcg(values):
        return sum(float(rel) / math.log2(rank + 1) for rank, rel in enumerate(values[:k], start=1))

    ideal = dcg(np.sort(labels)[::-1])
    if ideal == 0:
        return None if exclude_zero else 0.0
    order = np.lexsort((ties, -scores))
    return float(dcg(labels[order]) / ideal)


def ndcg_rows(labels, scores, tie_positions, k=10, *, exclude_zero=False):
    labels = np.asarray(labels)
    scores = np.broadcast_to(scores, labels.shape)
    return np.asarray([np.nan if (value := ndcg(y, s, tie_positions, k,
                      exclude_zero=exclude_zero)) is None else value
                      for y, s in zip(labels, scores)])


def bootstrap_indices(query_ids, resamples=10000, seed=42):
    if not len(query_ids) or list(query_ids) != sorted(set(query_ids)) or resamples < 1:
        raise ValueError("Sorted unique query IDs and positive resamples required")
    return np.random.default_rng(seed).integers(0, len(query_ids), (resamples, len(query_ids)))


def bootstrap(values, indices, confidence=0.95):
    values, indices = np.asarray(values, dtype=float), np.asarray(indices)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or indices.ndim != 2 or indices.shape[1] != len(values) or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer) or indices.min() < 0
            or indices.max() >= len(values) or not 0 < confidence < 1):
        raise ValueError("Invalid bootstrap inputs")
    means = values[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return {"mean": float(values.mean()), "lower": float(low), "upper": float(high)}


def paired_comparison(reference, other, indices, confidence=0.95):
    reference, other = np.asarray(reference, dtype=float), np.asarray(other, dtype=float)
    if reference.shape != other.shape:
        raise ValueError("Paired vectors must align")
    differences = reference - other
    interval = bootstrap(differences, indices, confidence)
    if len(differences) < 2:
        p = None
    elif np.all(differences == differences[0]):
        p = 1.0 if differences[0] == 0 else 0.0
    else:
        p = float(ttest_rel(reference, other).pvalue)
    return {**interval, "p_value": p, "wins": int((differences > 0).sum()),
            "ties": int((differences == 0).sum()), "losses": int((differences < 0).sum()),
            "marker": "▲" if interval["lower"] > 0 else "▼" if interval["upper"] < 0 else "○"}
