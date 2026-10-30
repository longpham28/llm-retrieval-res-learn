from pathlib import Path
import copy
import importlib
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from llmrank.baselines import METHODS
from llmrank.baselines.response_match import response_scores
from llmrank.cli import main
from llmrank.config import to_toml
from llmrank.embed import HashEncoder, embed, load_encoder, resumable_vectors
from llmrank.evaluate import evaluate
from llmrank.io import read_json
from llmrank.run import run


@pytest.mark.parametrize("kind", ["bge", "mpnet"])
@pytest.mark.parametrize("api", ["string", "flags"])
@pytest.mark.parametrize("mismatch", [None, "pooling", "max_length"])
def test_load_encoder_pooling_apis(cfg, monkeypatch, kind, api, mismatch):
    cfg["embed"]["backend"] = "sentence-transformers"
    settings = cfg["embed"][kind]
    mode = settings["pooling"]
    if mismatch == "pooling":
        mode = "cls" if mode == "mean" else "mean"
    attributes = ({"pooling_mode": mode} if api == "string" else
                  {"pooling_mode_cls_token": mode == "cls", "pooling_mode_mean_tokens": mode == "mean"})
    pooling = SimpleNamespace(**attributes)

    class FakeEncoder:
        max_seq_length = settings["max_seq_length"] + (mismatch == "max_length")

        def float(self):
            return self

        def __getitem__(self, index):
            assert index == 1
            return pooling

    encoder = FakeEncoder()
    torch = SimpleNamespace(manual_seed=lambda seed: None, set_num_threads=lambda threads: None,
                            device=lambda name: SimpleNamespace(type=name),
                            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace()),
                                                     cudnn=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=lambda *args, **kwargs: encoder))
    if mismatch:
        with pytest.raises(ValueError, match="pooling or maximum sequence length"):
            load_encoder(cfg, kind)
    else:
        assert load_encoder(cfg, kind) is encoder


def test_embed_prefix_exact_dedup_and_reuse(prepared, monkeypatch):
    module = importlib.import_module("llmrank.embed")
    calls = []

    class SpyEncoder(HashEncoder):
        def encode(self, texts, **kwargs):
            calls.extend(texts)
            return super().encode(texts, **kwargs)

    monkeypatch.setattr(module, "load_encoder", lambda cfg, kind: SpyEncoder(64, 42))
    record = embed(prepared, "bge")
    root = Path(prepared["runtime"]["work_dir"])
    directory = root / "vectors" / "bge"
    prefix = prepared["embed"]["bge"]["query_prefix"]
    assert all(text.startswith(prefix) for text in calls[:50])
    assert calls[50] == " No result found "
    assert all(not text.startswith(prefix) for text in calls[50:])
    responses = pd.read_parquet(root / "prepared" / "responses.parquet")
    discovery_ids = record["discovery_query_ids"]
    models = record["models"]
    mapping = np.load(directory / "answer_ids.npy")
    vectors = np.load(directory / "answers.npy")
    with sqlite3.connect(directory / "texts.sqlite") as db:
        texts = dict(db.execute("SELECT id,text FROM texts"))
    assert len(texts) == responses.response.nunique() == len(vectors)
    assert mapping.shape == (8, 30)
    assert len(set(mapping[0])) == 1
    for row in responses.itertuples():
        assert texts[int(mapping[models.index(row.model), discovery_ids.index(row.query_id)])] == row.response
    before = len(calls)
    assert embed(prepared, "bge") == record
    assert len(calls) == before
    changed = copy.deepcopy(prepared)
    changed["embed"]["seed"] += 1
    assert embed(changed, "bge") == record
    assert len(calls) == before
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


def test_embedding_resume_and_configuration(cfg, tmp_path):
    path = tmp_path / "vectors.npy"
    texts = [f"text {i}" for i in range(41)]
    encoder = HashEncoder(64, 42)

    def interrupted(start, end):
        if start > 0:
            raise RuntimeError("interrupted")
        return texts[start:end]

    with pytest.raises(RuntimeError):
        resumable_vectors(path, len(texts), interrupted, encoder, cfg, "bge")
    starts = []

    def fetch(start, end):
        starts.append(start)
        return texts[start:end]

    values = resumable_vectors(path, len(texts), fetch, encoder, cfg, "bge")
    assert starts[0] == 17
    np.testing.assert_array_equal(values, encoder.encode(texts))
    changed = copy.deepcopy(cfg)
    changed["embed"]["seed"] += 1
    with pytest.raises(ValueError, match="configuration changed"):
        resumable_vectors(path, len(texts), fetch, encoder, changed, "bge")


def test_cli_synthetic_all_methods_and_both_pools(cfg, tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(to_toml(cfg))
    common = ["--config", str(config), "--smoke"]
    assert main(["download", "--from-dir", cfg["download"]["from_dir"], *common]) == 0
    assert main(["prepare", *common]) == 0
    for encoder in ("bge", "mpnet"):
        assert main(["embed", "--encoder", encoder, *common]) == 0
    for setting in ("all-llm", "new-llm"):
        for method, definition in METHODS.items():
            if setting in definition.settings:
                assert main(["run", "--setting", setting, "--method", method, *common]) == 0
        assert main(["evaluate", "--setting", setting, "--reference", "random", *common]) == 0
        output = Path(cfg["runtime"]["work_dir"]) / "eval" / setting
        summary = read_json(output / "summary.json")
        expected_pools = {"all-llm", "new-only"} if setting == "new-llm" else {"all-llm"}
        assert set(summary["pools"]) == expected_pools
        assert len(summary["pools"]["all-llm"]["query_ids"]) == 20
        assert all((output / name).exists() for name in ("table.md", "per_query.csv", "effective_config.toml"))
        if setting == "new-llm":
            assert len(summary["pools"]["new-only"]["query_ids"]) < 20
            splits = read_json(Path(cfg["runtime"]["work_dir"]) / "prepared" / "splits.json")
            for fold in range(5):
                selection = read_json(Path(cfg["runtime"]["work_dir"]) / "runs" / setting /
                                      "response-match" / f"fold{fold}" / "selection.json")
                assert selection["validation_llms"] == splits["existing_llms"]
        for method in summary["pools"]["all-llm"]["methods"].values():
            assert method["queries"] == 20
    root = Path(cfg["runtime"]["work_dir"])
    record = read_json(root / "runs" / "all-llm" / "knn" / "fold0" / "run.json")
    assert record["training_folds"] == [1, 2, 3]
    query_folds = read_json(root / "prepared" / "splits.json")["query_folds"]
    assert all(query_folds[q] in [1, 2, 3] for q in record["training_query_ids"])
    assert record["selection"]["chosen"] in [5, 10]
    for setting in ("all-llm", "new-llm"):
        summary = read_json(root / "eval" / setting / "summary.json")
        selections = summary["pools"]["all-llm"]["methods"]["response-match"]["selection_by_fold"]
        for fold in range(5):
            selection = read_json(root / "runs" / setting / "response-match" /
                                  f"fold{fold}" / "selection.json")
            assert selection["parameter"] == "J"
            assert selection["chosen"] in [10, 20, 50, 100, 200]
            assert selection["effective_chosen"] == min(selection["chosen"], 30)
            assert selection["effective_j_values"]["200"] == 30
            assert selections[str(fold)] == selection


def test_module_entrypoint(cfg, tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(to_toml(cfg))
    completed = subprocess.run([sys.executable, "-B", "-m", "llmrank", "show-config", "--config", str(config)],
                               capture_output=True, text=True, check=True)
    assert '"backend" = "hash"' in completed.stdout
    for arguments in (["download", "--from-dir", cfg["download"]["from_dir"]], ["prepare"],
                       ["run", "--setting", "all-llm", "--method", "random"],
                       ["evaluate", "--setting", "all-llm"]):
        subprocess.run([sys.executable, "-B", "-m", "llmrank", *arguments,
                        "--config", str(config), "--smoke"], capture_output=True, text=True, check=True)
    assert (Path(cfg["runtime"]["work_dir"]) / "eval" / "all-llm" / "summary.json").exists()


def test_label_free_does_not_read_labels(prepared, monkeypatch):
    module = importlib.import_module("llmrank.run")

    def reject(*args, **kwargs):
        raise AssertionError("Unexpected label read")

    monkeypatch.setattr(module, "read_labels", reject)
    for method in ("random", "answer-rate"):
        assert len(run(prepared, "all-llm", method, [0])) == 1


def test_reject_unsupported_and_incomplete_runs(prepared):
    with pytest.raises(ValueError, match="unavailable"):
        run(prepared, "new-llm", "avg-relevance")
    run(prepared, "all-llm", "random", [0])
    with pytest.raises(FileNotFoundError):
        evaluate(prepared, "all-llm")
    assert len(run(prepared, "all-llm", "random", [0])) == 1


def test_response_matching_cache_reuse_and_j_invalidation(prepared, monkeypatch):
    record = embed(prepared, "bge")
    directory = Path(prepared["runtime"]["work_dir"]) / "vectors" / "bge"
    expected = response_scores(prepared, record)
    cache = read_json(directory / "response_match_v1.json")
    assert cache["j_values"] == [10, 20, 50, 100, 200]
    assert cache["effective_j_values"] == {"10": 10, "20": 20, "50": 30, "100": 30, "200": 30}
    for scores in expected.values():
        assert scores.shape == (20, 8)
        np.testing.assert_array_equal(scores[:, :3], 0)
    np.testing.assert_array_equal(expected[50], expected[200])

    from llmrank.baselines.response_match import neighbor_scores

    def reject(*args, **kwargs):
        raise AssertionError("Unexpected response matching computation")

    monkeypatch.setattr("llmrank.baselines.response_match.neighbor_scores", reject)
    actual = response_scores(prepared, record)
    for j in expected:
        np.testing.assert_array_equal(actual[j], expected[j])

    calls = []

    def spy(*args):
        calls.append(args[-1])
        return neighbor_scores(*args)

    monkeypatch.setattr("llmrank.baselines.response_match.neighbor_scores", spy)
    prepared["baselines"]["response_match"]["j_values"] = [1, 10, 200]
    changed = response_scores(prepared, record)
    assert calls == [[1, 10, 200]]
    assert list(changed) == [1, 10, 200]
    np.testing.assert_array_equal(changed[10], expected[10])
    assert read_json(directory / "response_match_v1.json")["j_values"] == [1, 10, 200]


def test_response_matching_reads_prepared_categories_and_all_discovery_splits(prepared):
    record = embed(prepared, "bge")
    root = Path(prepared["runtime"]["work_dir"])
    directory = root / "vectors" / "bge"
    path = root / "prepared" / "responses.parquet"
    responses = pd.read_parquet(path).sample(frac=1, random_state=42)
    # Use the prepared category, even when it disagrees with the response text.
    mask = responses.model.eq(record["models"][3])
    responses.loc[mask, "category"] = np.where(responses.loc[mask, "split"].eq("val"),
                                                "informative", "refusal")
    responses.to_parquet(path, index=False)
    prepared["baselines"]["response_match"]["j_values"] = [200]
    scores = response_scores(prepared, record)[200]
    queries = np.load(directory / "queries.npy")
    answers = np.load(directory / "answers.npy")
    ids = np.load(directory / "answer_ids.npy")
    informative = responses.pivot(index="model", columns="query_id", values="category").reindex(
        index=record["models"], columns=record["discovery_query_ids"]).eq("informative").to_numpy()
    assert set(responses.split) == {"train", "val"}
    expected = np.zeros_like(scores)
    for row, query in enumerate(queries):
        for model in range(len(ids)):
            expected[row, model] = sum(float(query @ answers[ids[model, i]])
                if informative[model, i] else 0 for i in range(ids.shape[1])) / ids.shape[1]
    np.testing.assert_allclose(scores, expected, atol=1e-7)


@pytest.mark.parametrize("field", ["models", "query_ids", "discovery_query_ids"])
def test_vector_loading_checks_alignment(prepared, field):
    from llmrank.embed import load_vectors
    from llmrank.io import write_json

    record = embed(prepared, "bge")
    record[field] = record[field][::-1]
    path = Path(prepared["runtime"]["work_dir"]) / "vectors" / "bge" / "vectors.json"
    write_json(path, record)
    with pytest.raises(ValueError, match="order mismatch"):
        load_vectors(prepared, "bge")
