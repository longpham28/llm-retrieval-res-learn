import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from llmrank.benchmark import measure_pipeline, timed
from llmrank.cli import main
from llmrank.config import load_config, to_toml
from llmrank.cost import data_volumes, load_projection, single_token_model
from llmrank.efficiency import ResidentPools, selected_evidence
from llmrank.embed import embed
from llmrank.io import read_json, write_json
from llmrank.prefix import PairEvidence
from llmrank.stage1 import collate_generation, fit, load_backbone, tokenize


def test_timing_harness_counts_dependencies_and_clock(monkeypatch):
    calls, syncs = [], []
    monkeypatch.setattr("llmrank.benchmark.time.perf_counter", iter(range(100)).__next__)
    monkeypatch.setattr("llmrank.benchmark.synchronize", syncs.append)

    def stage(name, previous, result):
        def call(value):
            assert value == previous
            calls.append(name)
            return result
        return call

    result = measure_pipeline([("encode", stage("encode", None, "q")),
        ("retrieve", stage("retrieve", "q", "e")), ("score", stage("score", "e", "s")),
        ("sort", stage("sort", "s", "r"))], "cpu", 1, 5)
    assert calls == ["encode", "retrieve", "score", "sort"] * 6
    assert len(syncs) == 60
    for name in ("encode", "retrieve", "score", "sort"):
        assert result[name] == {"median_seconds": 1, "runs_seconds": [1] * 5}
    assert result["end_to_end"] == {"median_seconds": 9, "runs_seconds": [9] * 5}
    events = []
    monkeypatch.setattr("llmrank.benchmark.time.perf_counter", iter([4, 9]).__next__)
    monkeypatch.setattr("llmrank.benchmark.synchronize", lambda _: events.append("sync"))
    assert timed(lambda: events.append("work") or 7, "cpu") == (7, 5)
    assert events == ["sync", "work", "sync"]


def test_resident_selection_all_candidates_and_source_pairs():
    rng = np.random.default_rng(7)
    pools = ResidentPools(2, 8, 5, 4, rng, "cpu")
    evidence = selected_evidence(7, 3, 4)
    query = np.array([1, 0, 0, 0], np.float32)
    pools.select(query, evidence, 3, "cpu")
    for m in range(7):
        slot = m % 2
        choices = (pools.responses[slot] @ torch.from_numpy(query)).topk(3).indices
        np.testing.assert_array_equal(evidence.answers[m * 3:(m + 1) * 3], pools.responses[slot, choices])
        qids = pools.sources[slot, choices].numpy()
        np.testing.assert_array_equal(evidence.queries[m * 3:(m + 1) * 3], pools.queries[qids])


class WordTokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        self.calls.append(text)
        return text.split()


def test_volume_categories_pair_counts_and_dedup(tmp_path):
    texts = ["No result found", " No result found ", "I don't know", "facts here", "facts here", "", None]
    frame = pd.DataFrame({"model": ["m"] * 7, "query_id": list("abcdefg"), "response": texts,
                          "split": ["train"] * 4 + ["val", "train", "val"]})
    path = tmp_path / "responses.parquet"
    frame.to_parquet(path)
    tokenizer = WordTokenizer()
    result = data_volumes(path, tokenizer, tmp_path,
                          no_result_text="No result found", expected_queries=7).iloc[0]
    assert result.discovery_calls == 7 and result.output_tokens == 13
    assert result.no_result_responses == 2 and result.no_result_tokens == 6
    assert result.refusal_responses == 1 and result.refusal_tokens == 3
    assert result.informative_responses == 2 and result.informative_tokens == 4
    assert result.empty_responses == 2 and result.empty_tokens == 0
    assert result.P_m == 4 and result.R_m == 1 and result.R_kept == 4
    assert len(tokenizer.calls) == len(set(texts) - {None})


def test_single_token_step_b_frozen_and_other_tokens_unchanged(tmp_path):
    cfg = load_config(smoke=True, overrides=['embed.cpu_threads=1'])
    torch.set_num_threads(1)
    torch.manual_seed(7)
    backbone, tokenizer = load_backbone(cfg)
    answers = np.eye(3, dtype=np.float32)
    ids = np.array([[1], [0]], np.int32)
    evidence = PairEvidence(ids, ids.copy(), answers, answers, ["new"])
    projection = torch.randn(backbone.config.hidden_size, 3)
    model = single_token_model(backbone, tokenizer, "new", evidence, cfg, projection)
    other = single_token_model(backbone, tokenizer, "other", PairEvidence(ids, ids.copy(), answers, answers,
                               ["other"]), cfg, projection)
    old_other = other.table.weight.detach().clone()
    old_token = model.table.weight.detach().clone()
    old_backbone = {n: p.clone() for n, p in backbone.state_dict().items()}
    pairs = np.array([[0, 0, 0], [1, 0, 1]], np.int32)
    qt, rt = tokenize(tokenizer, ["one", "two"], {0: "response first", 1: "second"}, cfg["stage1"])
    lengths = np.array([model.prefix_tokens + len(qt[q]) + len(rt[t]) for q, _, t in pairs])

    def batch(rows):
        return collate_generation(rows, qt, rt, pairs, tokenizer.pad_token_id, "cpu", prefix_tokens=model.prefix_tokens)

    state = fit(model, cfg["stage1"], pairs, lengths, batch, tmp_path, {}, seed=7)
    assert state["optimizer_groups"] == ["table.weight"]
    assert state["pairs_processed"] == 4
    assert not torch.equal(model.table.weight, old_token)
    assert torch.equal(other.table.weight, old_other)
    assert torch.equal(model.W.weight, projection) and not model.W.weight.requires_grad
    assert all(torch.equal(p, old_backbone[n]) for n, p in backbone.state_dict().items())


def test_efficiency_cli_smoke_outputs_and_overrides(tmp_path):
    root = tmp_path / "work"
    assert main(["efficiency", "--pools", "synthetic", "--smoke", "--device", "cpu", "--work-dir", str(root), "--seed", "7",
                 "--set", "embed.cpu_threads=1"]) == 0
    directory = root / "efficiency"
    summary = read_json(directory / "summary.json")
    assert set(summary) == {"device", "torch_version", "cuda_version", "settings", "mode"}
    assert summary["mode"] == "synthetic"
    assert summary["settings"]["n_values"] == [1, 2, 4]
    frame = pd.read_csv(directory / "timings.csv")
    assert len(frame) == 15 and set(frame.N) == {1, 2, 4}
    assert all(len(json.loads(runs)) == 5 for runs in frame.runs_seconds)
    assert (frame.median_seconds > 0).all() and (directory / "effective_config.toml").exists()
    assert main(["efficiency", "--pools", "synthetic", "--smoke", "--device", "cpu", "--work-dir", str(root),
                 "--n-values", "2", "--set", "embed.cpu_threads=1"]) == 0
    assert set(pd.read_csv(directory / "timings.csv").N) == {2}
    assert set(frame.batch_size) == {2048}
    assert main(["efficiency", "--pools", "synthetic", "--smoke", "--work-dir", str(root), "--set", "efficiency.n_values=[3, 5]",
                 "--set", "embed.cpu_threads=1"]) == 0
    assert set(pd.read_csv(directory / "timings.csv").N) == {3, 5}


def test_trained_projection_and_pool_isolation(tmp_path):
    cfg = load_config(work_dir=str(tmp_path))
    path = tmp_path / cfg["cost"]["checkpoint"]
    path.parent.mkdir(parents=True)
    projection = torch.randn(4, 3)
    torch.save({"W.weight": projection}, path)
    record = {"status": "finished", "stage": "step_a", "k": 5, "models": ["existing"]}
    write_json(path.parent / "run.json", record)
    loaded = load_projection(cfg, ["new"], ["existing"])
    assert torch.equal(loaded, projection)
    with pytest.raises(ValueError, match="held-out"):
        load_projection(cfg, ["existing"], ["existing"])
    with pytest.raises(ValueError, match="matching"):
        load_projection(cfg, ["new"], ["other"])


def test_cost_cli_tokens_only_without_vectors(prepared, tmp_path):
    cfg = prepared
    config = tmp_path / "settings.toml"
    config.write_text(to_toml(cfg))
    assert main(["cost", "--config", str(config), "--tokens-only", "--device", "cuda"]) == 0
    root = Path(cfg["runtime"]["work_dir"])
    directory = root / "cost"
    summary = read_json(directory / "summary.json")
    assert summary["device"] == "cpu" and summary["tokens_only"] and not summary["measured_llms"]
    assert len(pd.read_csv(directory / "per_llm.csv")) == 8
    assert pd.read_csv(directory / "timings.csv").empty
    assert {p.name for p in directory.iterdir()} == {"effective_config.toml", "summary.json", "timings.csv", "per_llm.csv"}
    assert not (root / "vectors").exists()
    assert main(["cost", "--config", str(config), "--tokens-only"]) == 0
    assert len(pd.read_csv(directory / "per_llm.csv")) == 8


def test_cost_cli_smoke_training(prepared, tmp_path):
    cfg = prepared
    embed(cfg, "bge")
    embed(cfg, "bge-v1.5")
    config = tmp_path / "settings.toml"
    config.write_text(to_toml(cfg))
    assert main(["cost", "--config", str(config), "--smoke"]) == 0
    directory = Path(cfg["runtime"]["work_dir"]) / "cost"
    summary = read_json(directory / "summary.json")
    assert summary["status"] == "finished"
    timings = pd.read_csv(directory / "timings.csv")
    assert set(timings.stage) == {"encoding", "pair_build", "tokenize_prepare", "training"}
    assert not list(directory.glob("onboarding-*")) and not list(directory.rglob("*.pt"))
