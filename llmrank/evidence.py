"""Distinct response retrieval and source-query provenance without labels."""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from .config import save_config
from .embed import load_vectors
from .io import read_json, write_json
from .run import load_metadata


def paraphrases(vectors, threshold, batch_size, device="cpu"):
    import torch

    values = torch.as_tensor(np.array(vectors), device=device)
    values = values / values.norm(dim=1, keepdim=True)
    result = np.empty((len(values), len(values)), dtype=bool)
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            result[start:start + batch_size] = (values[start:start + batch_size] @ values.T > threshold).cpu().numpy()
    np.fill_diagonal(result, False)
    return result


def not_nrf_pairs(answer_ids, keep, splits):
    """Model-major targets from train discovery queries; refusals and empty text stay."""
    if answer_ids.shape[1] != len(splits) or not set(splits) <= {"train", "val"}:
        raise ValueError("Invalid discovery split alignment")
    rows = []
    for model, ids in enumerate(answer_ids):
        queries = np.flatnonzero(keep[ids] & (np.asarray(splits) == "train"))
        rows.append(np.column_stack([queries, np.full(len(queries), model), ids[queries]]))
    return np.concatenate(rows).astype(np.int32)


def distinct_dev_texts(answers, response_ids, targets, keep, k):
    """Exact inner-product search with complete boundary ties before ID ordering."""
    import faiss

    unique = np.unique(response_ids[keep[response_ids]])
    result = np.full((len(targets), k), -1, np.int32)
    if not len(unique) or not k:
        return result
    index = faiss.IndexFlatIP(answers.shape[1])
    index.add(np.ascontiguousarray(answers[unique], dtype=np.float32))
    take = min(k + 1, len(unique))
    values = np.ascontiguousarray(targets, dtype=np.float32)
    scores, positions = index.search(values, take)
    for row in range(len(values)):
        take_row = take
        s, p = scores[row], positions[row]
        while take_row < len(unique) and s[k - 1] == s[-1]:
            take_row = min(2 * take_row, len(unique))
            expanded_scores, expanded_positions = index.search(values, take_row)
            s, p = expanded_scores[row], expanded_positions[row]
        order = np.lexsort((unique[p], -s))[:k]
        chosen = unique[p[order]]
        result[row, :len(chosen)] = chosen
    return result


def retrieve(answers, response_ids, targets, discovery_vectors, query_ids, keep, k,
             *, target_indices=None, para=None, batch_size=256, device="cpu"):
    """Return response IDs and eligible source row indices, with trailing -1 padding."""
    if k < 0 or len(response_ids) != len(query_ids) or len(set(query_ids)) != len(query_ids):
        raise ValueError("Invalid retrieval size or discovery alignment")
    texts = np.full((len(targets), k), -1, np.int32)
    sources = np.full_like(texts, -1)
    unique, inverse = np.unique(response_ids, return_inverse=True)
    query_order = np.array(sorted(range(len(query_ids)), key=lambda j: query_ids[j]), dtype=np.int64)
    occurrences = {int(t): query_order[response_ids[query_order] == t] for t in unique}
    response_vectors = np.asarray(answers[unique])
    if target_indices is None:
        dev_texts = distinct_dev_texts(answers, response_ids, targets, keep, k)
    else:
        import torch
        response_tensor = torch.as_tensor(np.array(response_vectors), device=device)
    for start in range(0, len(targets), batch_size):
        end = min(start + batch_size, len(targets))
        target = np.asarray(targets[start:end])
        allowed = np.broadcast_to(keep[response_ids], (end - start, len(response_ids))).copy()
        if target_indices is not None:
            indices = np.asarray(target_indices[start:end])
            own = indices[:, None] == np.arange(len(response_ids))[None, :]
            similar = para[indices] if para is not None else np.zeros_like(own)
            identical = response_ids[None, :] == response_ids[indices, None]
            nrf = np.broadcast_to(~keep[response_ids], own.shape)
            excluded = own | similar | identical | nrf
            allowed &= ~excluded
        if target_indices is None:
            selected = dev_texts[start:end]
        else:
            with torch.inference_mode():
                scores = (torch.as_tensor(np.array(target), device=device) @ response_tensor.T).cpu().numpy()
            available = np.zeros(scores.shape, dtype=bool)
            for row in range(end - start):
                available[row, inverse[allowed[row]]] = True
            scores[~available] = -np.inf
            order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            selected = unique[order].astype(np.int32)
            selected[~np.isfinite(np.take_along_axis(scores, order, axis=1))] = -1
        texts[start:end, :selected.shape[1]] = selected
        query_scores = target @ np.asarray(discovery_vectors).T
        for row, chosen in enumerate(selected):
            for slot, text in enumerate(chosen):
                if text < 0:
                    continue
                candidates = occurrences[int(text)]
                candidates = candidates[allowed[row, candidates]]
                sources[start + row, slot] = candidates[np.argmax(query_scores[row, candidates])]
    return texts, sources


def load_sources(cfg, *, symmetric=False):
    root, queries, models, _, splits = load_metadata(cfg)
    load_vectors(cfg, "bge")
    discovery = pd.read_parquet(root / "prepared" / "discovery.parquet").sort_values("query_id").reset_index(drop=True)
    directory = root / "vectors" / "bge"
    arrays = {name: np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
              for name in ("answers", "answer_ids", "queries", "discovery_queries")}
    dimension = cfg["embed"]["hash_dimension"] if cfg["embed"]["backend"] == "hash" else cfg["model"]["vector_dimension"]
    if (arrays["answer_ids"].shape != (len(models), len(discovery))
            or arrays["queries"].shape != (len(queries), dimension)
            or arrays["discovery_queries"].shape != (len(discovery), dimension)
            or arrays["answers"].ndim != 2 or arrays["answers"].shape[1] != dimension):
        raise ValueError("Invalid vector dimensions")
    keep = np.empty(len(arrays["answers"]), bool)
    with sqlite3.connect(directory / "texts.sqlite") as database:
        cursor = database.execute("SELECT id, text FROM texts ORDER BY id")
        count = 0
        while rows := cursor.fetchmany(cfg["data"]["arrow_batch_size"]):
            if [r[0] for r in rows] != list(range(count, count + len(rows))):
                raise ValueError("Noncontiguous text IDs")
            keep[count:count + len(rows)] = [r[1] != cfg["evidence"]["no_result_text"] for r in rows]
            count += len(rows)
        if count != len(keep):
            raise ValueError("Text count differs from vectors")
    if symmetric:
        load_vectors(cfg, "bge-v1.5")
        path = root / "vectors" / "bge-v1.5"
        arrays["symmetric"] = np.load(path / "discovery_queries.npy", mmap_mode="r", allow_pickle=False)
        if arrays["symmetric"].shape != arrays["discovery_queries"].shape:
            raise ValueError("Symmetric discovery vector shape mismatch")
    return root, queries, models, discovery, splits, arrays, keep


def build_dev_cache(cfg):
    k = cfg["evidence"]["k_max"]
    if type(k) is not int or k < 1:
        raise ValueError("k-max must be positive")
    directory = Path(cfg["runtime"]["work_dir"]) / "evidence"
    record_path = directory / "dev_pairs.json"
    if record_path.exists():
        return read_json(record_path)
    root, queries, models, discovery, _, arrays, keep = load_sources(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    save_config(cfg, directory)
    shape = (len(queries), len(models), k)
    texts = np.lib.format.open_memmap(directory / "dev_pairs.text_ids.npy", mode="w+", dtype=np.int32, shape=shape)
    sources = np.lib.format.open_memmap(directory / "dev_pairs.query_ids.npy", mode="w+", dtype=np.int32, shape=shape)
    for model, ids in enumerate(arrays["answer_ids"]):
        texts[:, model], sources[:, model] = retrieve(
            arrays["answers"], ids, arrays["queries"], arrays["discovery_queries"],
            discovery.query_id.tolist(), keep, k, batch_size=cfg["evidence"]["batch_size"])
    texts.flush()
    sources.flush()
    record = {"shape": list(shape),
              "models": models, "dev_query_ids": queries.query_id.tolist(),
              "discovery_query_ids": discovery.query_id.tolist(),
              "selection": "cosine descending, text ID ascending; exact NRF excluded; distinct texts",
              "source_query": "eligible LLM occurrence; query cosine descending, query ID ascending",
              "query_ids": "row indices into discovery_query_ids; paired trailing -1 padding"}
    write_json(record_path, record)
    return record
