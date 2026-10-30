"""Fold-isolated fitting, validation selection and complete predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .baselines import METHODS, response_scores
from .baselines.simple import label_matrix
from .config import save_config
from .embed import load_vectors
from .io import read_json, write_json
from .metrics import ndcg_rows


def load_metadata(cfg):
    root = Path(cfg["runtime"]["work_dir"])
    directory = root / "prepared"
    if read_json(directory / "summary.json")["smoke"] != cfg["runtime"]["smoke"]:
        raise ValueError("Smoke mode must match prepared data")
    tie_record = read_json(directory / "tie_order.json")
    if tie_record["seed"] != cfg["metrics"]["tie_seed"]:
        raise ValueError("Tie seed changed; prepare the data again")
    frame = pd.read_parquet(directory / "rank.parquet", columns=["query_id", "query", "model", "fold"])
    queries = frame[["query_id", "query", "fold"]].drop_duplicates().sort_values("query_id").reset_index(drop=True)
    if queries.query_id.duplicated().any() or set(queries.fold) != set(range(cfg["data"]["folds"])):
        raise ValueError("Invalid query folds")
    models = sorted(frame.model.unique())
    permutation = tie_record["permutation"]
    if len(permutation) != len(models) or set(permutation) != set(models):
        raise ValueError("Tie permutation LLM coverage mismatch")
    ties = {model: pos for pos, model in enumerate(permutation)}
    splits = read_json(directory / "splits.json")
    existing, new = splits["existing_llms"], splits["new_llms"]
    if (len(set(existing)) != len(existing) or len(set(new)) != len(new)
            or set(existing) & set(new) or set(existing) | set(new) != set(models)):
        raise ValueError("Invalid LLM split coverage or overlap")
    return root, queries, models, ties, splits


def read_labels(path, folds, models):
    return pq.read_table(path, columns=["query_id", "model", "label", "fold"],
                         filters=[("fold", "in", list(folds)), ("model", "in", list(models))]).to_pandas()


def select_parameter(candidates, validation_labels, models, tie_order, *, k=10, exclude_zero=False):
    matrix = label_matrix(validation_labels, models)
    ties = [tie_order[model] for model in models]
    values = {}
    for parameter in sorted(candidates):
        scores = np.asarray(candidates[parameter])
        if scores.shape != matrix.shape:
            raise ValueError("Validation scores must align with sorted query IDs and candidate LLMs")
        metrics = ndcg_rows(matrix.to_numpy(), scores, ties, k, exclude_zero=exclude_zero)
        if not np.isfinite(metrics).any():
            raise ValueError("No evaluable validation queries")
        values[parameter] = float(pd.Series(metrics).mean())
    if not values:
        raise ValueError("No validation candidates")
    chosen = min(values, key=lambda parameter: (-values[parameter], parameter))
    return chosen, values


def prediction_frame(queries, models, scores, fold, seed):
    values = np.broadcast_to(scores, (len(queries), len(models)))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction scores")
    return pd.DataFrame({"query_id": np.repeat(queries.query_id.to_numpy(), len(models)),
                         "model": np.tile(models, len(queries)), "score": values.ravel(),
                         "fold": fold, "seed": seed})


def write_predictions(path, frames):
    path = Path(path)
    writer = None
    try:
        for frame in frames:
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression="zstd")
            writer.write_table(table)
        if writer is None:
            raise ValueError("No prediction frames")
    finally:
        if writer is not None:
            writer.close()


def run(cfg, setting, method_name, folds=None, *, k=None, llm_slot=None, no_stage1=None, resume=False):
    if method_name == "evidence":
        from .ranking import run_evidence
        return run_evidence(cfg, setting, folds, k=k, llm_slot=llm_slot, no_stage1=no_stage1, resume=resume)
    if any(value is not None for value in (k, llm_slot, no_stage1)) or resume:
        raise ValueError("Evidence options and resume require --method evidence")
    method = METHODS[method_name]
    if setting not in method.settings:
        raise ValueError(f"{method_name} is unavailable for {setting}")
    root, queries, models, ties, splits = load_metadata(cfg)
    folds = list(range(cfg["data"]["folds"])) if folds is None else list(folds)
    if not folds or len(set(folds)) != len(folds) or not set(folds) <= set(queries.fold):
        raise ValueError("Folds must be distinct prepared fold IDs")
    context = {"cfg": cfg, "queries": queries, "models": models}
    vector_record = None
    if method.encoder:
        vector_record = load_vectors(cfg, method.encoder)
        if method.encoder == "mpnet":
            context["vectors"] = np.load(root / "vectors" / "mpnet" / "queries.npy", mmap_mode="r")
        else:
            context["response_scores"] = response_scores(cfg, vector_record)
    if method_name == "answer-rate":
        context["stats"] = pd.read_parquet(root / "prepared" / "llm_stats.parquet")
    val_models = splits["existing_llms"] if setting == "new-llm" else models
    val_columns = pd.Index(models).get_indexer(val_models)
    records = []
    for fold in folds:
        directory = root / "runs" / setting / method_name / f"fold{fold}"
        directory.mkdir(parents=True, exist_ok=True)
        save_config(cfg, directory)
        val_fold = (fold - 1) % cfg["data"]["folds"]
        test_mask, val_mask = queries.fold.eq(fold).to_numpy(), queries.fold.eq(val_fold).to_numpy()
        train_folds = [f for f in range(cfg["data"]["folds"]) if f not in (fold, val_fold)]
        if method.training_labels:
            context["training"] = read_labels(root / "prepared" / "rank.parquet", train_folds, models)
        candidates = method.build(context)
        selection = None
        if method.parameter:
            labels = read_labels(root / "prepared" / "rank.parquet", [val_fold], val_models)
            chosen, values = select_parameter(
                {p: np.broadcast_to(s, (len(queries), len(models)))[val_mask][:, val_columns]
                 for p, s in candidates.items()}, labels, val_models, ties,
                k=cfg["metrics"]["k"], exclude_zero=setting == "new-llm")
            selection = {"parameter": method.parameter, "chosen": chosen,
                         "validation_ndcg": {str(p): value for p, value in values.items()},
                         "validation_query_ids": queries.loc[val_mask, "query_id"].tolist(),
                         "validation_llms": val_models, "tie_break": "smallest parameter"}
            if method_name == "response-match":
                count = len(vector_record["discovery_query_ids"])
                selection["effective_j_values"] = {str(j): min(j, count) for j in candidates}
                selection["effective_chosen"] = min(chosen, count)
            selection["excluded_validation_query_ids"] = (sorted(labels.groupby("query_id").label.max()
                .loc[lambda values: values == 0].index) if setting == "new-llm" else [])
            selection["excluded_validation_query_count"] = len(selection["excluded_validation_query_ids"])
            selected = {0: candidates[chosen]}
            write_json(directory / "selection.json", selection)
        else:
            selected = candidates

        def frames():
            for seed, scores in selected.items():
                all_scores = np.broadcast_to(scores, (len(queries), len(models)))
                yield prediction_frame(queries[test_mask], models, all_scores[test_mask], fold, seed)

        write_predictions(directory / "predictions.parquet", frames())
        record = {"setting": setting, "method": method_name, "fold": fold, "validation_fold": val_fold,
                  "training_folds": train_folds if method.training_labels else [],
                  "training_query_ids": sorted(context["training"].query_id.unique()) if method.training_labels else [],
                  "test_query_ids": queries.loc[test_mask, "query_id"].tolist(),
                  "models": models, "seeds": list(selected), "selection": selection}
        write_json(directory / "run.json", record)
        records.append(record)
    return records
