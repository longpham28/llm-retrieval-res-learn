"""Evidence recipes, pretraining transfer and fold-isolated prediction."""

from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .config import check_resume_config, save_config
from .evidence import build_dev_cache, load_sources
from .initialization import canonical_initial_state
from .io import read_json, write_json
from .prefix import PairEvidence
from .recipes import recipe_name, stage1_source
from .run import load_metadata, read_labels, write_predictions
from .stage1 import atomic_save, load_backbone
from .training import setup_runtime
from .stage2 import (AnswerRateSlot, EvidenceStage2Model, encode_queries, fit, score_frame,
                     standardise_answer_rates)


def load_stage1(cfg, setting, k, slot, models, splits):
    source_slot, stages = stage1_source(setting, slot)
    base = Path(cfg["runtime"]["work_dir"]) / "stage1" / setting / f"k{k}_{source_slot}"
    records, values = [], []
    for stage in stages:
        directory = base / stage
        if not (directory / "run.json").is_file() or not (directory / "final_trainable.pt").is_file():
            command = f"stage1 --setting {setting} --k {k} --llm-slot {source_slot}"
            raise ValueError(f"Missing Stage 1 artifacts in stage1/{setting}/k{k}_{source_slot}/{stage}; run llmrank {command}")
        record = read_json(directory / "run.json")
        value = torch.load(directory / "final_trainable.pt", map_location="cpu", weights_only=True)
        records.append(record)
        values.append(value)
    projection = values[0].get("W.weight")
    tokens = None
    if slot == "token":
        lookup = {}
        for record, value in zip(records, values):
            lookup.update(zip(record["models"], value["table.weight"]))
        tokens = torch.stack([lookup[m] for m in models])
    return tokens, projection


def fold_frames(cfg, setting, fold, root, queries, models, splits):
    validation_fold = (fold - 1) % cfg["data"]["folds"]
    train_folds = [f for f in range(cfg["data"]["folds"]) if f not in (fold, validation_fold)]
    train_models = splits["existing_llms"] if setting == "new-llm" else models
    frames = []
    for folds in (train_folds, [validation_fold]):
        labels = read_labels(root / "prepared" / "rank.parquet", folds, train_models)
        frame = labels.merge(queries[["query_id", "query"]], on="query_id", validate="many_to_one")
        frame = frame.sort_values(["query_id", "model"]).reset_index(drop=True)
        if (frame.empty or frame.duplicated(["query_id", "model"]).any()
                or set(frame.model) != set(train_models) or not frame.label.isin([0, 1, 2]).all()
                or not frame.groupby("query_id").size().eq(len(train_models)).all()):
            raise ValueError("Training and validation require complete labelled candidate lists")
        frames.append(frame)
    train, val = frames
    if cfg["runtime"]["smoke"]:
        chosen = sorted(train.query_id.unique())[:cfg["stage2"]["smoke"]["train_queries"]]
        train = train[train.query_id.isin(chosen)].reset_index(drop=True)
    test_queries = queries[queries.fold.eq(fold)]
    all_test = test_queries.merge(pd.DataFrame({"model": models}), how="cross")
    test_models = splits["new_llms"] if setting == "new-llm" else models
    test = all_test[all_test.model.isin(test_models)].reset_index(drop=True)
    if set(train.query_id) & set(val.query_id) or (set(train.query_id) | set(val.query_id)) & set(test.query_id):
        raise ValueError("Fold query pools overlap")
    return train, val, test, all_test, validation_fold, train_folds


def run_evidence(cfg, setting, folds=None, *, k=None, llm_slot=None, no_stage1=None, resume=False):
    cfg = deepcopy(cfg)
    for key, value in (("k", k), ("llm_slot", llm_slot), ("no_stage1", no_stage1)):
        if value is not None:
            cfg["stage2"][key] = value
    k, slot, no_stage1 = (cfg["stage2"][key] for key in ("k", "llm_slot", "no_stage1"))
    name = recipe_name(setting, k, slot, no_stage1)
    root, queries, models, ties, splits = load_metadata(cfg)
    folds = list(range(cfg["data"]["folds"])) if folds is None else list(folds)
    if not folds or len(set(folds)) != len(folds) or not set(folds) <= set(queries.fold):
        raise ValueError("Folds must be distinct prepared fold IDs")
    _, _, _, _, _, arrays, _ = load_sources(cfg, symmetric=bool(k and not no_stage1))
    evidence = None
    if k:
        if k > cfg["evidence"]["k_max"]:
            raise ValueError("Evidence cache k-max is smaller than requested k")
        build_dev_cache(cfg)
        text_ids = np.load(root / "evidence" / "dev_pairs.text_ids.npy", mmap_mode="r")[:, :, :k]
        source_ids = np.load(root / "evidence" / "dev_pairs.query_ids.npy", mmap_mode="r")[:, :, :k]
        if text_ids.shape != (len(queries), len(models), k) or source_ids.shape != text_ids.shape:
            raise ValueError("Evidence cache shape differs from requested ranking")
        evidence = PairEvidence(text_ids, source_ids, arrays["answers"], arrays["discovery_queries"], models)
    tokens, projection = (None, None) if no_stage1 else load_stage1(
        cfg, setting, k, slot, models, splits)
    settings = deepcopy(cfg["stage2"])
    setup_runtime(threads=cfg["embed"]["cpu_threads"])
    seed, device = cfg["runtime"]["seed"], torch.device(cfg["runtime"]["device"])
    query_indices = {q: i for i, q in enumerate(queries.query_id)}
    results = []
    for fold in folds:
        directory = root / "runs" / setting / name / f"fold{fold}"
        directory.mkdir(parents=True, exist_ok=True)
        train, val, test, all_test, val_fold, train_folds = fold_frames(cfg, setting, fold, root, queries, models, splits)
        partitions = {role: {"queries": sorted(f.query_id.unique()), "models": sorted(f.model.unique())}
                      for role, f in (("train", train), ("validation", val), ("test", test))}
        record_path = directory / "run.json"
        if resume and (record_path.exists() or (directory / "checkpoint.pt").exists()):
            check_resume_config(cfg, directory, ("data", "embed", "model", "evidence", "stage1", "stage2"))
        if resume and record_path.exists():
            previous = read_json(record_path)
            if previous["status"] == "finished":
                results.append(previous)
                continue
        start = time.monotonic()
        setup_runtime(seed, device=device)
        backbone, tokenizer = load_backbone(cfg)
        initialization = {}
        fold_tokens, fold_projection = tokens, projection
        if no_stage1:
            initial = canonical_initial_state(backbone.get_input_embeddings(), tokenizer, models, evidence,
                                              cfg["model"], seed, settings["initialization_environment"], directory)
            fold_tokens, fold_projection = initial["tokens"], initial["W"]
            initialization["projection"] = initial["info"]
            setup_runtime(seed, device=device, seed_host=False)
        affine = None
        if slot == "answer-rate":
            stats_path = root / "prepared" / "llm_stats.parquet"
            z, standardization = standardise_answer_rates(pd.read_parquet(stats_path), models, splits["existing_llms"])
            base_ids = tokenizer.encode(cfg["model"]["token_base_text"], add_special_tokens=False)
            base = backbone.get_input_embeddings().weight[base_ids].detach().float().mean(0).cpu()
            affine = AnswerRateSlot(z, base, seed, cfg["model"]["token_noise_std"])
            initialization["answer_rate"] = standardization
        model = EvidenceStage2Model(backbone, models, fold_tokens, fold_projection, settings,
                    evidence=evidence, llm_slot=slot, train_tokens=no_stage1, affine=affine).to(device)
        query_cache = encode_queries(tokenizer, pd.concat([train["query"], val["query"]]), cfg["stage1"]["max_query_tokens"])
        record = {"partitions": partitions, "setting": setting, "method": name, "fold": fold,
                  "seeds": [seed], "seed": seed, "validation_fold": val_fold, "training_folds": train_folds,
                  "training_query_ids": sorted(train.query_id.unique()), "test_query_ids": sorted(test.query_id.unique()),
                  "models": models, "status": "running", "initialization": initialization}
        save_config(cfg, directory)
        write_json(record_path, record)
        state = fit(model, tokenizer, train, val, settings, directory, cfg, seed=seed, ties=ties,
                    query_cache=query_cache, query_indices=query_indices,
                    resume=resume and (directory / "checkpoint.pt").exists())
        atomic_save(state["best_weights"], directory / "best_trainable.pt")
        query_cache.update(encode_queries(tokenizer, all_test["query"], cfg["stage1"]["max_query_tokens"]))
        scoring_start = time.monotonic()
        predictions = score_frame(model, tokenizer, all_test, settings["eval_pairs_per_batch"], query_cache, query_indices)
        predictions = predictions.assign(fold=fold, seed=seed)
        write_predictions(directory / "predictions.parquet", [predictions])
        record.update(status="finished", best_epoch=state["best_epoch"], best_validation_ndcg=state["best_score"],
                      validation_curve=state["history"], optimizer_groups=state["optimizer_groups"],
                      timings={"total_seconds": time.monotonic() - start,
                               "prediction_seconds": time.monotonic() - scoring_start})
        write_json(record_path, record)
        results.append(record)
        del model, backbone
    return results
