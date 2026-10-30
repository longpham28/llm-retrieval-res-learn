"""Discovery volume and the isolated cost of adding a single LLM."""

from copy import deepcopy
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from .benchmark import environment, setup, timed
from .config import save_config
from .data.prepare import response_category
from .embed import encode, load_encoder
from .evidence import load_sources, paraphrases
from .io import read_json, write_json
from .prefix import EvidencePrefixModel, PairEvidence, configure_stage
from .stage1 import build_training_cache, collate_generation, fit, load_backbone, load_tokenizer, tokenize
from .run import load_metadata


ARROW_BATCH_SIZE = 32768
TOKENIZER_BATCH_SIZE = 256
CATEGORIES = ("no_result", "refusal", "empty", "informative")


def response_lengths(tokenizer, texts, batch_size):
    result = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        if callable(tokenizer):
            encoded = tokenizer(batch, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
        else:
            encoded = [tokenizer.encode(text, add_special_tokens=False) for text in batch]
        result.extend(map(len, encoded))
    return result


def data_volumes(path, tokenizer, directory, *, no_result_text, expected_queries):
    """Stream responses; exact-text token cache and distinct counts live on scratch disk."""
    totals = {}
    with tempfile.TemporaryDirectory(prefix="volume-", dir=directory) as scratch:
        with sqlite3.connect(Path(scratch) / "counts.sqlite") as db:
            db.execute("CREATE TABLE texts (id INTEGER PRIMARY KEY, text TEXT UNIQUE, tokens INTEGER, category TEXT)")
            db.execute("CREATE TABLE membership (model TEXT, text_id INTEGER, PRIMARY KEY(model,text_id)) WITHOUT ROWID")
            columns = ["model", "query_id", "response", "split"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=ARROW_BATCH_SIZE, columns=columns):
                frame = batch.to_pandas()
                texts = frame.response.fillna("").tolist()
                unique = list(dict.fromkeys(texts))
                cached, missing = {}, []
                for text in unique:
                    found = db.execute("SELECT id,tokens,category FROM texts WHERE text=?", (text,)).fetchone()
                    if found is None:
                        missing.append(text)
                    else:
                        cached[text] = found
                lengths = response_lengths(tokenizer, missing, TOKENIZER_BATCH_SIZE)
                for text, count in zip(missing, lengths):
                    category = response_category(text)
                    cursor = db.execute("INSERT INTO texts(text,tokens,category) VALUES (?,?,?)", (text, count, category))
                    cached[text] = (cursor.lastrowid, count, category)
                memberships = []
                for row, text in zip(frame.itertuples(index=False), texts):
                    if row.split not in ("train", "val"):
                        raise ValueError("Prepared responses require train/val splits")
                    text_id, count, category = cached[text]
                    stats = totals.setdefault(row.model, {"model": row.model, "discovery_calls": 0,
                        "output_tokens": 0, "P_m": 0, **{f"{c}_{key}": 0 for c in CATEGORIES
                                                          for key in ("responses", "tokens")}})
                    stats["discovery_calls"] += 1
                    stats["output_tokens"] += count
                    stats[f"{category}_responses"] += 1
                    stats[f"{category}_tokens"] += count
                    stats["P_m"] += int(row.split == "train" and text != no_result_text)
                    memberships.append((row.model, text_id))
                db.executemany("INSERT OR IGNORE INTO membership VALUES (?,?)", memberships)
                db.commit()
            if not totals or any(row["discovery_calls"] != expected_queries for row in totals.values()):
                raise ValueError("Response coverage differs from prepared discovery queries")
            for model, stats in totals.items():
                stats["R_m"] = db.execute("SELECT COUNT(*) FROM membership m JOIN texts t ON m.text_id=t.id "
                    "WHERE m.model=? AND t.category='informative'", (model,)).fetchone()[0]
                stats["R_kept"] = db.execute("SELECT COUNT(*) FROM membership m JOIN texts t ON m.text_id=t.id "
                    "WHERE m.model=? AND t.text!=?", (model, no_result_text)).fetchone()[0]
    return pd.DataFrame([totals[m] for m in sorted(totals)])


def single_token_model(backbone, tokenizer, name, evidence, cfg, projection):
    model = EvidencePrefixModel(backbone, [name], tokenizer, cfg["model"], cfg["runtime"]["seed"],
                                evidence=evidence).to(cfg["runtime"]["device"])
    configure_stage(model, "step_b", projection=projection)
    return model


def load_projection(cfg, selected, existing):
    path = Path(cfg["cost"]["checkpoint"])
    if not path.is_absolute():
        path = Path(cfg["runtime"]["work_dir"]) / path
    record = read_json(path.parent / "run.json")
    if (record["status"] != "finished" or record["stage"] != "step_a" or record["k"] != cfg["cost"]["k"]
            or record["models"] != list(existing) or set(selected) & set(record["models"])):
        raise ValueError("A matching trained Step A projection with held-out selected LLMs is required")
    state = torch.load(path, map_location="cpu", weights_only=True)
    projection = state["W.weight"]
    if projection.ndim != 2 or not torch.isfinite(projection).all():
        raise ValueError("Finite Step A projection required")
    return projection


def cost(cfg, *, explicit_llms=False):
    if cfg["cost"]["tokens_only"]:
        cfg = deepcopy(cfg)
        cfg["runtime"]["device"] = "cpu"
    cfg = setup(cfg)
    settings, smoke = cfg["cost"], cfg["runtime"]["smoke"]
    tokens_only = settings["tokens_only"]
    root = Path(cfg["runtime"]["work_dir"])
    load_metadata(cfg)
    discovery = pd.read_parquet(root / "prepared" / "discovery.parquet").sort_values("query_id").reset_index(drop=True)
    directory = root / "cost"
    directory.mkdir(parents=True, exist_ok=True)
    save_config(cfg, directory)
    device = cfg["runtime"]["device"]
    tokenizer, tokenizer_load = timed(lambda: load_tokenizer(cfg), device)
    volumes, volume_seconds = timed(lambda: data_volumes(root / "prepared" / "responses.parquet", tokenizer,
        directory, no_result_text=cfg["evidence"]["no_result_text"], expected_queries=len(discovery)), device)
    volumes.to_csv(directory / "per_llm.csv", index=False)
    timings = []
    summary = {**environment(device), "seed": cfg["runtime"]["seed"], "smoke": smoke, "status": "running",
        "tokens_only": tokens_only,
        "one_time_seconds": {"tokenizer_load": tokenizer_load, "data_volume": volume_seconds}}
    write_json(directory / "summary.json", summary)

    def save_reports():
        frame = pd.DataFrame(timings, columns=["model", "stage", "seconds"])
        frame.to_csv(directory / "timings.csv", index=False)
        write_json(directory / "summary.json", summary)

    save_reports()
    if tokens_only:
        summary.update(status="finished", measured_llms=[], volume_llms=volumes.model.tolist())
        save_reports()
        return summary
    _, _, models, discovery, splits, arrays, keep = load_sources(cfg, symmetric=True)
    selected = settings["llms"]
    if smoke and not explicit_llms and not set(selected) <= set(splits["new_llms"]):
        selected = splits["new_llms"][:settings["smoke"]["llms"]]
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(splits["new_llms"]):
        raise ValueError("Select distinct prepared new-pool LLM IDs")
    projection, seconds = timed(lambda: None if smoke else
        load_projection(cfg, selected, splits["existing_llms"]), device)
    summary["one_time_seconds"]["projection_load"] = seconds
    summary["measured_llms"] = selected
    encoder, seconds = timed(lambda: load_encoder(cfg, "bge"), device)
    summary["one_time_seconds"]["encoder_load"] = seconds
    para, seconds = timed(lambda: paraphrases(arrays["symmetric"], cfg["evidence"]["paraphrase_threshold"],
        cfg["evidence"]["batch_size"], "cpu"), "cpu")
    summary["one_time_seconds"]["paraphrases"] = seconds
    def load_training_model():
        backbone, tokenizer = load_backbone(cfg)
        return backbone.to(device), tokenizer

    (backbone, tokenizer), seconds = timed(load_training_model, device)
    summary["one_time_seconds"]["backbone_and_tokenizer_load"] = seconds
    with tempfile.TemporaryDirectory(prefix="onboarding-", dir=directory) as scratch:
        with sqlite3.connect(f"file:{(root / 'vectors' / 'bge' / 'texts.sqlite').as_posix()}?mode=ro", uri=True) as db:
            for index, name in enumerate(selected):
                m = models.index(name)
                ids = np.unique(arrays["answer_ids"][m])
                ids = ids[keep[ids]]

                def encode_responses():
                    texts = [db.execute("SELECT text FROM texts WHERE id=?", (int(t),)).fetchone()[0] for t in ids]
                    return encode(encoder, texts, cfg, "bge") if texts else np.empty((0, arrays["answers"].shape[1]))

                _, seconds = timed(encode_responses, device)
                timings.append({"model": name, "stage": "encoding", "seconds": seconds})
                destination = Path(scratch) / str(index)
                built, seconds = timed(lambda: build_training_cache(destination / "data", cfg, models, [name], discovery,
                    arrays, keep, para, settings["k"]), device)
                timings.append({"model": name, "stage": "pair_build", "seconds": seconds})
                pairs, text_ids, query_ids = built
                def prepare():
                    nonlocal projection
                    evidence = PairEvidence(text_ids, query_ids, arrays["answers"], arrays["discovery_queries"], [name])
                    if projection is None:
                        projection = torch.randn(backbone.config.hidden_size, arrays["answers"].shape[1]) / arrays["answers"].shape[1]**.5
                    model = single_token_model(backbone, tokenizer, name, evidence, cfg, projection)
                    qids, inverse = np.unique(pairs[:, 0], return_inverse=True)
                    compact = np.array(pairs, copy=True)
                    compact[:, 0] = inverse
                    responses = {int(t): db.execute("SELECT text FROM texts WHERE id=?", (int(t),)).fetchone()[0]
                                 for t in np.unique(pairs[:, 2])}
                    qt, rt = tokenize(tokenizer, discovery["query"].iloc[qids], responses, cfg["stage1"])
                    lengths = np.array([model.prefix_tokens + len(qt[q]) + len(rt[t]) for q, _, t in compact])
                    return model, compact, qt, rt, lengths

                (model, compact, qt, rt, lengths), seconds = timed(prepare, device)
                timings.append({"model": name, "stage": "tokenize_prepare", "seconds": seconds})

                def make_batch(rows):
                    return collate_generation(rows, qt, rt, compact, tokenizer.pad_token_id, device,
                                              prefix_tokens=model.prefix_tokens)

                _, seconds = timed(lambda: fit(model, cfg["stage1"], compact, lengths, make_batch, destination,
                    cfg, seed=cfg["runtime"]["seed"],
                    max_steps=cfg["stage1"]["smoke"]["max_steps"] if smoke else None), device)
                timings.append({"model": name, "stage": "training", "seconds": seconds})
                save_reports()
                del model
    summary["status"] = "finished"
    save_reports()
    return summary
