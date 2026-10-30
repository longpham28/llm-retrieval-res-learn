"""Label-free response matching over nearest discovery queries."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..config import save_config
from ..io import read_json, write_json


def _validate_j_values(j_values):
    if not j_values or any(type(j) is not int or j < 1 for j in j_values):
        raise ValueError("Response matching requires positive integer J values")
    if len(set(j_values)) != len(j_values):
        raise ValueError("Response matching requires distinct J values")


def neighbor_scores(answer_vectors, answer_ids, query_vectors, discovery_vectors,
                    informative, j_values):
    """Return {requested J: (dev queries, models) scores} for unit vectors.

    answer_ids and informative are model-by-discovery-query arrays. Neighbors
    include every discovery row, with similarity ties broken by row index.
    Non-informative responses contribute zero and remain in the denominator.
    J is capped at the discovery count; requested J values remain the keys.
    """
    _validate_j_values(j_values)
    answer_ids = np.asarray(answer_ids)
    informative = np.asarray(informative, dtype=bool)
    query_vectors = np.asarray(query_vectors, dtype=np.float32)
    discovery_vectors = np.asarray(discovery_vectors, dtype=np.float32)
    if (query_vectors.ndim != 2 or discovery_vectors.ndim != 2
            or answer_vectors.ndim != 2 or answer_ids.ndim != 2
            or query_vectors.shape[1] != discovery_vectors.shape[1]
            or answer_vectors.shape[1] != query_vectors.shape[1]
            or answer_ids.shape[1] != len(discovery_vectors)
            or informative.shape != answer_ids.shape or not answer_ids.size):
        raise ValueError("Invalid response matching vector or category dimensions")
    if (not np.issubdtype(answer_ids.dtype, np.integer)
            or answer_ids.min() < 0 or answer_ids.max() >= len(answer_vectors)):
        raise ValueError("Invalid response matching answer IDs")
    effective = {j: min(j, len(discovery_vectors)) for j in j_values}
    scores = {j: np.empty((len(query_vectors), len(answer_ids)), dtype=np.float32)
              for j in j_values}
    similarities = query_vectors @ discovery_vectors.T
    for row, query in enumerate(query_vectors):
        nearest = np.argsort(-similarities[row], kind="stable")[:max(effective.values())]
        ids, answered = answer_ids[:, nearest], informative[:, nearest]
        contributions = np.zeros(ids.shape, dtype=np.float32)
        # Score each selected informative text once, in bounded vector batches.
        unique_ids, inverse = np.unique(ids[answered], return_inverse=True)
        cosines = np.empty(len(unique_ids), dtype=np.float32)
        for start in range(0, len(unique_ids), 4096):
            end = min(start + 4096, len(unique_ids))
            cosines[start:end] = answer_vectors[unique_ids[start:end]] @ query
        contributions[answered] = cosines[inverse]
        cumulative = np.cumsum(contributions, axis=1)
        for j, count in effective.items():
            scores[j][row] = cumulative[:, count - 1] / count
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Nonfinite response matching scores")
    return scores


def _informative_responses(path, vector_record, batch_size):
    """Read prepared categories in exactly the BGE answer-ID grid order."""
    models = pd.Index(vector_record["models"])
    queries = pd.Index(vector_record["discovery_query_ids"])
    informative = np.zeros((len(models), len(queries)), dtype=bool)
    seen = np.zeros_like(informative)
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=batch_size, columns=["query_id", "model", "category"]):
        frame = batch.to_pandas()
        rows, cols = models.get_indexer(frame.model), queries.get_indexer(frame.query_id)
        if ((rows < 0).any() or (cols < 0).any() or seen[rows, cols].any()
                or len(np.unique(rows * len(queries) + cols)) != len(frame)):
            raise ValueError("Invalid response matching category alignment")
        informative[rows, cols] = frame.category.eq("informative").to_numpy()
        seen[rows, cols] = True
    if not seen.all():
        raise ValueError("Incomplete response matching categories")
    return informative


def response_scores(cfg, vector_record):
    """Load or cache {requested J: (dev queries, models) score matrices}."""
    root = Path(cfg["runtime"]["work_dir"])
    directory = root / "vectors" / "bge"
    j_values = cfg["baselines"]["response_match"]["j_values"]
    _validate_j_values(j_values)
    count = len(vector_record["discovery_query_ids"])
    if not count:
        raise ValueError("Response matching requires discovery queries")
    path = directory / "response_match_v1.json"
    score_path = directory / "response_match_v1.npy"
    responses_path = root / "prepared" / "responses.parquet"
    sources = [directory / f"{name}.npy" for name in
               ("answers", "answer_ids", "queries", "discovery_queries")]
    sources.append(responses_path)
    record = {"version": 1, "j_values": j_values,
              "effective_j_values": {str(j): min(j, count) for j in j_values},
              **{key: vector_record[key] for key in
                 ("query_ids", "models", "discovery_query_ids")},
              "sources": {str(source.relative_to(root)):
                          {"size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
                          for source in sources}}
    if not (path.exists() and score_path.exists() and read_json(path) == record):
        save_config(cfg, directory)
        arrays = [np.load(source, mmap_mode="r", allow_pickle=False) for source in sources[:-1]]
        answers, ids, queries, discovery = arrays
        if (queries.shape[0] != len(vector_record["query_ids"])
                or ids.shape != (len(vector_record["models"]), count)):
            raise ValueError("Invalid response matching query or model alignment")
        informative = _informative_responses(responses_path, vector_record,
                                             cfg["data"]["arrow_batch_size"])
        scores = neighbor_scores(answers, ids, queries, discovery, informative, j_values)
        partial = score_path.with_suffix(".partial.npy")
        np.save(partial, np.stack([scores[j] for j in j_values]), allow_pickle=False)
        partial.replace(score_path)
        write_json(path, record, checkpoint=True)
    scores = np.load(score_path, mmap_mode="r", allow_pickle=False)
    shape = (len(j_values), len(vector_record["query_ids"]), len(vector_record["models"]))
    if scores.shape != shape:
        raise ValueError("Invalid response matching score shape")
    return {j: scores[row] for row, j in enumerate(j_values)}
