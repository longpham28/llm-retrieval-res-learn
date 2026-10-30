"""Label-free scores and training-label summaries."""

import numpy as np


def random_scores(models, seed):
    order = np.random.default_rng(seed).permutation(sorted(models))
    scores = dict(zip(order, range(len(models), 0, -1)))
    return np.asarray([scores[model] for model in models], dtype=float)


def answer_rate(stats, models):
    indexed = stats.set_index("model")
    if indexed.index.duplicated().any() or set(indexed.index) != set(models):
        raise ValueError("Answer rate LLM coverage mismatch")
    return indexed.loc[models, "answer_rate"].to_numpy(dtype=float)


def label_matrix(labels, models):
    if (labels.empty or labels.duplicated(["query_id", "model"]).any()
            or not labels.label.isin([0, 1, 2]).all() or set(labels.model) != set(models)):
        raise ValueError("Invalid complete training label slates")
    matrix = labels.pivot(index="query_id", columns="model", values="label").reindex(columns=models).sort_index()
    if matrix.isna().any().any():
        raise ValueError("Incomplete training label slates")
    return matrix.astype(np.int64)


def avg_relevance(labels, models):
    matrix = label_matrix(labels, models).to_numpy()
    return matrix.sum(axis=0, dtype=np.int64) / len(matrix)


def avg_rank(labels, models):
    return -label_matrix(labels, models).rank(axis=1, ascending=False, method="average").mean(axis=0).to_numpy()
