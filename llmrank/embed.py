"""Pinned float32 encoders and resumable exact-text response vectors."""

from pathlib import Path
import hashlib
import sqlite3

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import check_resume_config, save_config
from .io import read_json, write_json


class HashEncoder:
    """Deterministic normalized vectors for pipeline tests."""

    def __init__(self, dimension, seed):
        self.dimension, self.seed = dimension, seed

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            digest = hashlib.new("SHA256", (str(self.seed) + "\0" + text).encode()).digest()
            vector = np.random.default_rng(int.from_bytes(digest[:8], "little")).normal(size=self.dimension)
            vectors.append(vector / np.linalg.norm(vector))
        return np.asarray(vectors, dtype=np.float32)


def load_encoder(cfg, kind, *, preserve_precision=False):
    settings = cfg["embed"]
    from .training import setup_runtime

    setup_runtime(settings["seed"], device=None)
    if settings["backend"] == "hash":
        return HashEncoder(settings["hash_dimension"], settings["seed"])
    import torch
    from sentence_transformers import SentenceTransformer

    setup_runtime(settings["seed"], threads=settings["cpu_threads"], seed_host=False,
                  preserve_precision=preserve_precision)
    model = settings[kind]
    encoder = SentenceTransformer(model["model"], revision=model["revision"],
                                  local_files_only=settings["local_files_only"],
                                  device=cfg["runtime"]["device"])
    encoder.float()
    if kind == "bge-v1.5":
        encoder.default_prompt_name = None
    pooling = encoder[1]
    mode = getattr(pooling, "pooling_mode", None)
    if mode is None:
        cls = getattr(pooling, "pooling_mode_cls_token", False)
        mean = getattr(pooling, "pooling_mode_mean_tokens", False)
        mode = "cls" if cls and not mean else "mean" if mean and not cls else None
    if encoder.max_seq_length != model["max_seq_length"] or mode != model["pooling"]:
        raise ValueError("Encoder pooling or maximum sequence length differs from configuration")
    return encoder


def encode(encoder, texts, cfg, kind):
    model, settings = cfg["embed"][kind], cfg["embed"]
    vectors = np.asarray(encoder.encode(list(texts), batch_size=model["batch_size"],
                         device=cfg["runtime"]["device"], normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
    dimension = settings["hash_dimension"] if settings["backend"] == "hash" else model["dimension"]
    if (vectors.shape != (len(texts), dimension) or not np.isfinite(vectors).all()
            or not np.all(np.abs(np.linalg.norm(vectors, axis=1) - 1) <= settings["norm_tolerance"])):
        raise ValueError("Invalid normalized float32 embeddings")
    return vectors


def resumable_vectors(path, count, fetch, encoder, cfg, kind):
    path = Path(path)
    checkpoint = path.with_suffix(".progress.json")
    if checkpoint.exists():
        check_resume_config(cfg, path.parent, ("embed", "data"))
    save_config(cfg, path.parent)
    state = read_json(checkpoint) if checkpoint.exists() else {"completed": 0}
    completed = state["completed"]
    dimension = cfg["embed"]["hash_dimension"] if cfg["embed"]["backend"] == "hash" else cfg["embed"][kind]["dimension"]
    vectors = np.load(path, mmap_mode="r+") if completed else None
    if (not 0 <= completed <= count or vectors is not None and
            (vectors.shape != (count, dimension) or vectors.dtype != np.float32)):
        raise ValueError("Invalid resumed vector array")
    while completed < count:
        end = min(count, completed + cfg["embed"][kind].get("chunk_size", cfg["embed"]["chunk_size"]))
        texts = fetch(completed, end)
        if len(texts) != end - completed:
            raise ValueError("Incomplete embedding text source")
        values = encode(encoder, texts, cfg, kind)
        if vectors is None:
            vectors = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(count, dimension))
        vectors[completed:end] = values
        vectors.flush()
        write_json(checkpoint, {"completed": end}, checkpoint=True)
        completed = end
    return vectors


def dense_mapping(prepared, discovery, models, directory, cfg):
    record_path = directory / "mapping.json"
    if record_path.exists():
        record = read_json(record_path)
        return record["unique_texts"]
    database = directory / "texts.sqlite"
    database.unlink(missing_ok=True)
    mapping = np.lib.format.open_memmap(directory / "answer_ids.npy", mode="w+", dtype=np.int32,
                                        shape=(len(models), len(discovery)))
    mapping[:] = -1
    qi, mi = pd.Index(discovery.query_id), pd.Index(models)
    unique = 0
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE texts (id INTEGER PRIMARY KEY, text TEXT UNIQUE NOT NULL COLLATE BINARY)")
        for batch in pq.ParquetFile(prepared / "responses.parquet").iter_batches(
                batch_size=cfg["data"]["arrow_batch_size"], columns=["query_id", "model", "response"]):
            frame = batch.to_pandas()
            rows, cols = mi.get_indexer(frame.model), qi.get_indexer(frame.query_id)
            if ((rows < 0).any() or (cols < 0).any() or (mapping[rows, cols] >= 0).any()
                    or len(set(rows * len(discovery) + cols)) != len(frame)):
                raise ValueError("Invalid discovery answer mapping")
            ids = {}
            for text in frame.response.unique():
                found = db.execute("SELECT id FROM texts WHERE text=?", (text,)).fetchone()
                if found is None:
                    db.execute("INSERT INTO texts VALUES (?,?)", (unique, text))
                    ids[text] = unique
                    unique += 1
                else:
                    ids[text] = found[0]
            mapping[rows, cols] = frame.response.map(ids).to_numpy()
            db.commit()
    mapping.flush()
    if (mapping < 0).any():
        raise ValueError("Incomplete answer mapping")
    write_json(record_path, {"unique_texts": unique})
    return unique


def embed(cfg, kind):
    root = Path(cfg["runtime"]["work_dir"])
    prepared, directory = root / "prepared", root / "vectors" / kind
    from .run import load_metadata

    load_metadata(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    finished = directory / "vectors.json"
    if finished.exists():
        return load_vectors(cfg, kind)
    encoder = load_encoder(cfg, kind)
    rank = pd.read_parquet(prepared / "rank.parquet", columns=["query_id", "query", "fold", "model"])
    queries = rank[["query_id", "query", "fold"]].drop_duplicates().sort_values("query_id").reset_index(drop=True)
    models = sorted(rank.model.unique())
    prefix = cfg["embed"][kind]["query_prefix"]
    texts = [prefix + text for text in queries["query"]]
    resumable_vectors(directory / "queries.npy", len(texts), lambda a, b: texts[a:b],
                      encoder, cfg, kind)
    discovery_ids = []
    if kind in ("bge", "bge-v1.5"):
        discovery = pd.read_parquet(prepared / "discovery.parquet").sort_values("query_id").reset_index(drop=True)
        discovery_ids = discovery.query_id.tolist()
        discovery_texts = [prefix + text for text in discovery["query"]]
        resumable_vectors(directory / "discovery_queries.npy", len(discovery_texts),
                          lambda a, b: discovery_texts[a:b], encoder, cfg, kind)
        if kind == "bge":
            count = dense_mapping(prepared, discovery, models, directory, cfg)
            with sqlite3.connect(directory / "texts.sqlite") as db:
                def fetch(start, end):
                    return [row[0] for row in db.execute(
                        "SELECT text FROM texts WHERE id>=? AND id<? ORDER BY id", (start, end))]
                resumable_vectors(directory / "answers.npy", count, fetch, encoder, cfg, kind)
    record = {"query_ids": queries.query_id.tolist(), "models": models,
              "discovery_query_ids": discovery_ids}
    write_json(finished, record)
    return record


def load_vectors(cfg, kind):
    directory = Path(cfg["runtime"]["work_dir"]) / "vectors" / kind
    record = read_json(directory / "vectors.json")
    from .run import load_metadata

    root, queries, models, _, _ = load_metadata(cfg)
    discovery_ids = (pd.read_parquet(root / "prepared" / "discovery.parquet").sort_values("query_id").query_id.tolist()
                     if kind in ("bge", "bge-v1.5") else [])
    if (record["models"] != models or record["query_ids"] != queries.query_id.tolist()
            or record["discovery_query_ids"] != discovery_ids):
        raise ValueError("Vector query or LLM order mismatch")
    return record
