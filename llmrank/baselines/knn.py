"""Cosine neighbours restricted to labelled training queries."""

import numpy as np
import pandas as pd

from .simple import label_matrix


def knn_scores(query_ids, vectors, training_labels, models, k_values):
    matrix = label_matrix(training_labels, models)
    index = pd.Index(query_ids)
    rows = index.get_indexer(matrix.index)
    if index.duplicated().any() or (rows < 0).any():
        raise ValueError("Unknown or duplicate query IDs")
    eligible = sorted(set(k for k in k_values if type(k) is int and 1 <= k <= len(matrix)))
    if not eligible:
        raise ValueError("No eligible neighbour count")
    similarities = np.asarray(vectors) @ np.asarray(vectors)[rows].T
    neighbours = np.asarray([np.lexsort((matrix.index.to_numpy(), -row))[:max(eligible)]
                             for row in similarities])
    labels = matrix.to_numpy(dtype=np.int64)
    return {k: np.asarray([labels[row[:k]].sum(axis=0, dtype=np.int64) / k for row in neighbours])
            for k in eligible}
