"""Validated out-of-fold evaluation and paired reports."""

import numpy as np
import pandas as pd

from .baselines import METHODS
from .config import save_config
from .io import read_json, write_json
from .metrics import bootstrap, bootstrap_indices, ndcg_rows, paired_comparison
from .run import load_metadata, read_labels


def method_metrics(predictions, truth, query_ids, models, ties, expected_seeds, *, k=10, exclude_zero=False):
    required = ["query_id", "model", "score", "seed", "fold"]
    if (not set(required) <= set(predictions) or predictions[required].isna().any().any()
            or predictions.duplicated(["query_id", "model", "seed"]).any()
            or set(predictions.query_id) != set(query_ids) or set(predictions.model) != set(models)
            or set(predictions.seed) != set(expected_seeds) or not np.isfinite(predictions.score).all()):
        raise ValueError("Invalid prediction coverage, seeds, uniqueness or scores")
    all_models = sorted(truth.model.unique())
    pairs = truth[["query_id", "fold"]].drop_duplicates().set_index("query_id")["fold"]
    if not np.array_equal(predictions.fold.to_numpy(), predictions.query_id.map(pairs).to_numpy()):
        raise ValueError("Prediction folds differ from prepared folds")
    pool_truth = truth[truth.model.isin(models)]
    matrix = pool_truth.pivot(index="query_id", columns="model", values="label").reindex(index=query_ids, columns=models)
    if matrix.isna().any().any() or not set(models) <= set(all_models):
        raise ValueError("Incomplete truth pool")
    values = []
    for seed in sorted(expected_seeds):
        frame = predictions[predictions.seed.eq(seed)]
        scores = frame.pivot(index="query_id", columns="model", values="score").reindex(index=query_ids, columns=models)
        if scores.isna().any().any():
            raise ValueError("Incomplete per-seed prediction slate")
        values.append(ndcg_rows(matrix.to_numpy(), scores.to_numpy(), [ties[m] for m in models],
                               k, exclude_zero=exclude_zero))
    values = np.asarray(values)
    keep = matrix.to_numpy().max(axis=1) > 0 if exclude_zero else np.ones(len(matrix), dtype=bool)
    kept_ids = np.asarray(query_ids)[keep]
    seed_metrics = pd.DataFrame({"query_id": np.tile(kept_ids, len(values)),
                                 "value": values[:, keep].ravel()})
    averaged = seed_metrics.groupby("query_id", sort=True).value.mean().reindex(kept_ids).to_numpy()
    result = pd.DataFrame({"query_id": np.asarray(query_ids)[keep],
                           "fold": pairs.loc[np.asarray(query_ids)[keep]].to_numpy(),
                           f"ndcg@{k}": averaged, "n_seeds": len(expected_seeds)})
    return result, np.asarray(query_ids)[~keep].tolist()


def interval_text(value):
    return f"{value['mean']:.6f} [{value['lower']:.6f}, {value['upper']:.6f}]"


def evaluate(cfg, setting, reference=None):
    from .recipes import is_evidence_method
    root, queries, models, ties, splits = load_metadata(cfg)
    directory = root / "runs" / setting
    if not directory.exists():
        raise ValueError("No runs found")
    methods = sorted(p.name for p in directory.iterdir() if p.is_dir() and list(p.glob("fold*/predictions.parquet")))
    if not methods or (reference and reference not in methods):
        raise ValueError("No methods found or reference method missing")
    truth = read_labels(root / "prepared" / "rank.parquet", range(cfg["data"]["folds"]), models)
    pools = {"new-only": splits["new_llms"], "all-llm": models} if setting == "new-llm" else {"all-llm": models}
    rows, exclusions, response_selections = [], {}, {}
    metric = f"ndcg@{cfg['metrics']['k']}"
    query_ids = queries.query_id.tolist()
    for method in methods:
        neural = is_evidence_method(method, setting)
        if not neural and (method not in METHODS or setting not in METHODS[method].settings):
            raise ValueError(f"Unsupported method in run directory: {method}")
        frames, seeds = [], None
        for fold in range(cfg["data"]["folds"]):
            path = directory / method / f"fold{fold}" / "predictions.parquet"
            record = read_json(path.parent / "run.json")
            if record["setting"] != setting or record["method"] != method or record["fold"] != fold:
                raise ValueError("Run setting, method or fold mismatch")
            if method == "response-match":
                response_selections[str(fold)] = record["selection"]
            if neural and record["status"] != "finished":
                raise ValueError("Ranking run is incomplete")
            if seeds is not None and record["seeds"] != seeds:
                raise ValueError("Run seeds differ between folds")
            seeds = record["seeds"]
            expected = ([cfg["runtime"]["seed"]] if neural else
                        cfg["baselines"]["random"]["seeds"] if METHODS[method].ensemble else [0])
            if seeds != expected:
                raise ValueError("Unexpected run seed set")
            frame = pd.read_parquet(path)
            if set(frame.query_id) != set(queries.loc[queries.fold.eq(fold), "query_id"]) or not frame.fold.eq(fold).all():
                raise ValueError("Fold prediction query coverage mismatch")
            frames.append(frame)
        predictions = pd.concat(frames, ignore_index=True)
        if set(predictions.model) != set(models):
            raise ValueError("Predictions must cover all prepared LLMs for both evaluation pools")
        for pool, candidates in pools.items():
            part = predictions[predictions.model.isin(candidates)]
            result, excluded = method_metrics(part, truth, query_ids, candidates, ties, seeds,
                                              k=cfg["metrics"]["k"], exclude_zero=pool == "new-only")
            rows.append(result.assign(method=method, pool=pool))
            exclusions.setdefault(pool, {})[method] = excluded
    per_query = pd.concat(rows, ignore_index=True).sort_values(["pool", "method", "query_id"])
    summary = {"setting": setting, "reference": reference, "metric": metric,
               "tie_seed": cfg["metrics"]["tie_seed"], "pools": {}, "bootstrap": {key: cfg["metrics"][key] for key in
                    ("bootstrap_seed", "bootstrap_resamples", "confidence")}}
    tables = []
    for pool in pools:
        part = per_query[per_query.pool.eq(pool)]
        pivot = part.pivot(index="query_id", columns="method", values=metric).sort_index()
        if pivot.empty or pivot.isna().any().any():
            raise ValueError("Methods require identical nonempty evaluation query sets")
        indices = bootstrap_indices(pivot.index.tolist(), cfg["metrics"]["bootstrap_resamples"],
                                    cfg["metrics"]["bootstrap_seed"])
        results = {}
        confidence_label = f"{100 * cfg['metrics']['confidence']:g}% CI"
        tables += [f"## {pool}", "", f"| Method | {metric} [{confidence_label}] |" +
                   (f" Reference − method [{confidence_label}] | p | W/T/L | Mark |" if reference else ""),
                   "| --- | --- |" + (" --- | --- | --- | --- |" if reference else "")]
        for method in methods:
            interval = bootstrap(pivot[method], indices, cfg["metrics"]["confidence"])
            results[method] = {**interval, "queries": len(pivot), "excluded_query_ids": exclusions[pool][method],
                               "excluded_count": len(exclusions[pool][method])}
            if method == "response-match":
                results[method]["selection_by_fold"] = response_selections
            row = f"| {method} | {interval_text(interval)} |"
            if reference:
                comparison = paired_comparison(pivot[reference], pivot[method], indices, cfg["metrics"]["confidence"])
                results[method]["reference_minus_method"] = comparison
                p = "undefined" if comparison["p_value"] is None else f"{comparison['p_value']:.6g}"
                row += (f" {interval_text(comparison)} | {p} | "
                        f"{comparison['wins']}/{comparison['ties']}/{comparison['losses']} | {comparison['marker']} |")
            tables.append(row)
        tables.append("")
        summary["pools"][pool] = {"query_ids": pivot.index.tolist(), "methods": results}
    if reference:
        tables.append("▲: interval above zero; ▼: interval below zero; ○: interval includes zero. W/T/L compares the reference to the method.")
    output = root / "eval" / setting
    save_config(cfg, output)
    per_query.to_csv(output / "per_query.csv", index=False)
    write_json(output / "summary.json", summary)
    (output / "table.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    return summary
