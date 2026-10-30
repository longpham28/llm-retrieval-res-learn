"""Deterministic partitions and bounded-memory response preparation."""

from collections import Counter
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from ..config import save_config
from ..io import write_json


JSON_CHUNK_BYTES = 1048576
BATCH_QUERIES = 100


REFUSAL_PATTERN = (
    r"^(?:[^,\r\n]{0,59},\s*)?(?:"
    r"(?:I|You) (?:"
    r"(?:do not|don't) have (?:the )?knowledge\b|"
    r"(?:do not|don't) have (?:enough |sufficient |any |the )?information\b|"
    r"(?:cannot|can't) (?:answer|provide)\b|"
    r"(?:do not|don't) know\b)|"
    r"(?:I am|You are) (?:unable to|not able to) (?:answer|provide)\b)"
)
_REFUSAL = re.compile(REFUSAL_PATTERN, re.IGNORECASE)
RESPONSE_SCHEMA = pa.schema([(name, pa.string()) for name in
    ("query_id", "query", "model", "response", "split", "category")])


def response_category(text):
    text = text.strip()
    if not text:
        return "empty"
    if text == "No result found":
        return "no_result"
    return "refusal" if _REFUSAL.match(text) else "informative"


def discovery_records(path, chunk_bytes=JSON_CHUNK_BYTES):
    """Iterate a top-level JSON mapping without retaining the entire file."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as handle:
        buffer = ""
        ended = False

        def fill():
            nonlocal buffer, ended
            block = handle.read(chunk_bytes)
            buffer += block
            ended = not block

        def trim():
            nonlocal buffer
            buffer = buffer.lstrip()
            while not buffer and not ended:
                fill()
                buffer = buffer.lstrip()

        def consume(token):
            nonlocal buffer
            trim()
            if not buffer.startswith(token):
                raise ValueError(f"Invalid discovery JSON: expected {token}")
            buffer = buffer[len(token):]

        def decode():
            nonlocal buffer
            trim()
            while True:
                try:
                    value, end = decoder.raw_decode(buffer)
                    buffer = buffer[end:]
                    return value
                except json.JSONDecodeError:
                    if ended:
                        raise ValueError("Invalid discovery JSON") from None
                    fill()

        consume("{")
        trim()
        if buffer.startswith("}"):
            raise ValueError("Discovery mapping must be nonempty")
        while True:
            query_id = decode()
            if not isinstance(query_id, str) or not query_id:
                raise ValueError("Discovery IDs must be nonempty strings")
            consume(":")
            record = decode()
            yield query_id, record
            trim()
            if buffer.startswith("}"):
                consume("}")
                trim()
                if buffer:
                    raise ValueError("Trailing discovery JSON content")
                break
            consume(",")


def assign_query_folds(query_ids, seed=42, folds=5):
    shuffled = (pd.Series(query_ids, dtype="string").drop_duplicates()
                .sample(frac=1, random_state=seed).reset_index(drop=True))
    return {str(q): i % folds for i, q in enumerate(shuffled)}


def assign_discovery_splits(query_ids, seed=42, train_ratio=0.9):
    ids = np.random.default_rng(seed).permutation(sorted(set(query_ids)))
    n_train = round(train_ratio * len(ids))
    return {str(q): "train" if i < n_train else "val" for i, q in enumerate(ids)}


def llm_split(ids, seed=42, new_count=226):
    ids = sorted(set(ids))
    if not 0 < new_count < len(ids):
        raise ValueError("New LLM count must leave both pools nonempty")
    new = sorted(np.random.default_rng(seed).permutation(ids)[:new_count].tolist())
    return sorted(set(ids) - set(new)), new


def tie_permutation(ids, seed=2027):
    return np.random.default_rng(seed).permutation(sorted(set(ids))).tolist()


def near_duplicates(discovery, dev, threshold=0.9):
    discovery = discovery.sort_values("query_id").reset_index(drop=True)
    dev = dev.sort_values("query_id").reset_index(drop=True)
    if set(discovery.query_id) & set(dev.query_id):
        raise ValueError("Discovery IDs overlap development IDs")
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(discovery["query"])
    matches = {}
    for query_id, vector in zip(dev.query_id, vectorizer.transform(dev["query"])):
        similarities = (vector @ vectors.T).tocsr()
        for index, score in zip(similarities.indices, similarities.data):
            if score >= threshold:
                matches.setdefault(str(discovery.iloc[index].query_id), []).append(
                    {"dev_query_id": str(query_id), "cosine": float(score)})
    return matches


def read_rank(dev_path, qrels_path):
    dev_rows, qrels_rows = [], []
    with Path(dev_path).open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2 or not fields[0] or not fields[1]:
                raise ValueError("Invalid development TSV")
            dev_rows.append(fields)
    with Path(qrels_path).open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) != 4 or fields[1] != "0" or fields[3] not in ("0", "1", "2"):
                raise ValueError("Invalid qrels row")
            qrels_rows.append((fields[0], fields[2], int(fields[3])))
    dev = pd.DataFrame(dev_rows, columns=["query_id", "query"])
    rank = pd.DataFrame(qrels_rows, columns=["query_id", "model", "label"])
    if dev.empty or rank.empty or dev.query_id.duplicated().any():
        raise ValueError("Nonempty unique development queries required")
    if set(dev.query_id) != set(rank.query_id) or rank.duplicated(["query_id", "model"]).any():
        raise ValueError("Development/qrels coverage or uniqueness mismatch")
    if rank.groupby("query_id").size().ne(rank.model.nunique()).any():
        raise ValueError("Incomplete qrels candidate slate")
    rank["query"] = rank.query_id.map(dev.set_index("query_id")["query"])
    return dev, rank


def inventory(paths, chunk_bytes):
    queries, occurrences = {}, Counter()
    models = None
    for path in paths:
        seen = set()
        for query_id, record in discovery_records(path, chunk_bytes):
            if query_id in seen:
                raise ValueError("Repeated discovery ID within one file")
            seen.add(query_id)
            if (not isinstance(record, dict) or not isinstance(record.get("query"), str)
                    or not isinstance(record.get("responses"), dict) or not record["responses"]):
                raise ValueError("Invalid discovery record")
            actual = set(record["responses"])
            if models is None:
                models = actual
            if actual != models or any(not isinstance(v, str) for v in record["responses"].values()):
                raise ValueError("Invalid discovery response slate")
            occurrences[query_id] += 1
            queries[query_id] = record["query"]
    overlap = {q for q, count in occurrences.items() if count > 1}
    rows = [(q, text) for q, text in queries.items() if q not in overlap]
    return pd.DataFrame(rows, columns=["query_id", "query"]), sorted(models), overlap


def prepare(cfg):
    root = Path(cfg["runtime"]["work_dir"])
    options, smoke = cfg["data"], cfg["runtime"]["smoke"]
    paths = {key: root / "raw" / value["filename"] for key, value in options["sources"].items()}
    dev, rank = read_rank(paths["dev_data"], paths["dev_qrels"])
    discovery_paths = [paths["discovery_data_1"], paths["discovery_data_2"]]
    discovery, models, overlap = inventory(discovery_paths, JSON_CHUNK_BYTES)
    if set(models) != set(rank.model):
        raise ValueError("Discovery and qrels LLM sets differ")
    assignments = assign_discovery_splits(discovery.query_id, options["seed"], options["discovery_train_ratio"])
    discovery["split"] = discovery.query_id.map(assignments)
    matches = near_duplicates(discovery, dev, options["near_duplicate_threshold"])
    excluded_counts = {split: sum(assignments[q] == split for q in matches) for split in ("train", "val")}
    discovery = discovery[~discovery.query_id.isin(matches)].sort_values("query_id").reset_index(drop=True)
    if smoke:
        selected = rank.query_id.drop_duplicates().iloc[:cfg["smoke"]["dev_queries"]]
        models = models[:cfg["smoke"]["llms"]]
        rank = rank[rank.query_id.isin(selected) & rank.model.isin(models)].copy()
        discovery = discovery.iloc[:cfg["smoke"]["discovery_queries"]].copy()
    folds = assign_query_folds(rank.query_id, options["seed"], options["folds"])
    rank["fold"] = rank.query_id.map(folds)
    sizes = [sum(v == fold for v in folds.values()) for fold in range(options["folds"])]
    if discovery.empty or set(folds.values()) != set(range(options["folds"])):
        raise ValueError("Insufficient queries for discovery or ranking folds")
    if not smoke:
        actual = (len(folds), len(models), len(discovery), len(overlap), sizes)
        expected = (options["expected_dev_queries"], options["expected_llms"],
                    options["expected_discovery_queries"], options["expected_overlap_ids"],
                    options["expected_fold_sizes"])
        if actual != expected:
            raise ValueError(f"Dataset counts differ: {actual}; expected {expected}")
    assignments = dict(zip(discovery.query_id, discovery.split))
    new_count = (min(len(models) - 1, max(1, round(len(models) * cfg["smoke"]["new_llm_fraction"])))
                 if smoke else options["new_llms"])
    existing, new = llm_split(models, options["seed"], new_count)
    permutation = tie_permutation(models, cfg["metrics"]["tie_seed"])
    directory = root / "prepared"
    directory.mkdir(parents=True, exist_ok=True)
    counters = {model: Counter() for model in models}
    model_set = set(models)
    columns = {name: [] for name in RESPONSE_SCHEMA.names}
    rows, buffered, visited = 0, 0, set()
    with pq.ParquetWriter(directory / "responses.parquet", RESPONSE_SCHEMA,
                          compression="zstd") as writer:
        for path in discovery_paths:
            for query_id, record in discovery_records(path, JSON_CHUNK_BYTES):
                if query_id not in assignments:
                    continue
                if query_id in visited:
                    raise ValueError("Duplicate retained discovery ID")
                visited.add(query_id)
                for model, text in record["responses"].items():
                    if model not in model_set:
                        continue
                    category = response_category(text)
                    values = (query_id, record["query"], model, text, assignments[query_id], category)
                    for name, value in zip(RESPONSE_SCHEMA.names, values):
                        columns[name].append(value)
                    counters[model][category] += 1
                    rows += 1
                buffered += 1
                if buffered >= BATCH_QUERIES:
                    writer.write_table(pa.Table.from_pydict(columns, schema=RESPONSE_SCHEMA))
                    columns = {name: [] for name in RESPONSE_SCHEMA.names}
                    buffered = 0
        if buffered:
            writer.write_table(pa.Table.from_pydict(columns, schema=RESPONSE_SCHEMA))
    if visited != set(assignments) or rows != len(discovery) * len(models):
        raise ValueError("Incomplete discovery response grid")
    stats = []
    for model in models:
        counts = counters[model]
        total = sum(counts.values())
        stats.append({"model": model, "responses": total,
                      **{category + "_count": counts[category] for category in
                         ("no_result", "refusal", "empty", "informative")},
                      "answer_rate": counts["informative"] / total})
    rank.to_parquet(directory / "rank.parquet", index=False)
    discovery.to_parquet(directory / "discovery.parquet", index=False)
    pd.DataFrame(stats).to_parquet(directory / "llm_stats.parquet", index=False)
    write_json(directory / "splits.json", {"query_folds": folds, "discovery_splits": assignments,
               "existing_llms": existing, "new_llms": new})
    write_json(directory / "tie_order.json", {"seed": cfg["metrics"]["tie_seed"], "permutation": permutation})
    write_json(directory / "exclusions.json", {"overlapping_ids": sorted(overlap),
               "near_duplicates": matches, "threshold": options["near_duplicate_threshold"],
               "counts_per_split": excluded_counts})
    save_config(cfg, directory)
    summary = {"counts": {"dev_queries": len(folds), "llms": len(models),
                "discovery_queries": len(discovery), "response_rows": rows,
                "fold_sizes": sizes, "new_llms": len(new), "existing_llms": len(existing),
                "discovery_splits": dict(Counter(assignments.values()))},
                "smoke": smoke}
    write_json(directory / "summary.json", summary)
    return summary
