from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
import torch

from llmrank.cli import main
from llmrank.config import load_config, to_toml
from llmrank.efficiency import (RaggedPools, efficiency, load_real_pools, load_trained,
                                selected_evidence)
from llmrank.embed import embed
from llmrank.evidence import build_dev_cache, load_sources
from llmrank.io import read_json
from llmrank.ranking import run_evidence
from llmrank.stage1 import stage1


@pytest.mark.parametrize("k", [1, 3, 5])
def test_ragged_topk_matches_numpy_with_boundary_ties_and_short_pools(k):
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    scores = np.array([1, .5, .5, .5, .5, .5, .5, 0, -1, 1, .5], np.float32)
    answers = np.column_stack([scores, np.sqrt(1 - scores**2)]).astype(np.float32)
    query = np.array([1, 0], np.float32)
    for lengths in ([0, 1, 3, 5, 11, 8], [0, 0]):
        offsets = np.r_[0, np.cumsum(lengths)]
        text_ids = np.concatenate([np.sort(rng.choice(len(answers), size=size, replace=False))
                                   for size in lengths]).astype(np.int32)
        vectors = torch.from_numpy(answers[text_ids])
        pools = RaggedPools(vectors, text_ids, offsets, np.arange(len(text_ids) + 1),
                            np.zeros(len(text_ids), np.int32), torch.from_numpy(query[None]), k)
        for n in range(1, len(lengths) + 1):
            selection = pools.select(torch.from_numpy(query), n)
            expected = np.full((n, k), -1, np.int32)
            for m in range(n):
                ids = text_ids[offsets[m]:offsets[m + 1]]
                order = np.lexsort((ids, -(answers[ids] @ query)))[:k]
                expected[m, :len(order)] = ids[order]
            np.testing.assert_array_equal(selection[0], expected)
            np.testing.assert_array_equal(selection[1], np.where(expected >= 0, 0, -1))
            evidence = selected_evidence(n, k, 2)
            pools.fill(evidence, selection, n)
            np.testing.assert_array_equal(evidence.text_ids[0] >= 0, expected >= 0)
            np.testing.assert_array_equal(evidence.source_query_ids, evidence.text_ids)
            np.testing.assert_array_equal(evidence.answers.reshape(n, k, 2)[expected >= 0],
                                          answers[expected[expected >= 0]])
            assert not evidence.answers.reshape(n, k, 2)[expected < 0].any()


def test_source_queries_use_llm_occurrences_and_query_id_ties():
    torch.set_num_threads(1)
    query_ids = ["z", "a", "b", "c"]
    query = np.array([1, 0], np.float32)
    arrays = {"answers": np.array([[1, 0], [0, 1], [1, 0]], np.float32),
              "answer_ids": np.array([[0, 0, 1, 2], [1, 2, 2, 2], [1, 1, 1, 1]], np.int32),
              "discovery_queries": np.array([[1, 0], [1, 0], [0, 1], [1, 0]], np.float32)}
    keep = np.array([True, False, True])
    pools = load_real_pools(arrays, keep, query_ids, 1, "cpu")
    texts, sources, _ = pools.select(torch.from_numpy(query), 3)
    np.testing.assert_array_equal(texts, [[0, 2, -1, -1, -1], [2, -1, -1, -1, -1], [-1] * 5])
    np.testing.assert_array_equal(sources, [[1, 3, -1, -1, -1], [1, -1, -1, -1, -1], [-1] * 5])
    for m, ids in enumerate(arrays["answer_ids"]):
        for text, source in zip(texts[m].tolist(), sources[m].tolist()):
            if text < 0:
                assert source == -1
                continue
            candidates = np.flatnonzero(ids == text)
            expected = min(candidates, key=lambda i: (-float(arrays["discovery_queries"][i] @ query), query_ids[i]))
            assert source == expected


@pytest.mark.parametrize("value", ['"real"', '"synthetic"'])
def test_pool_configuration(value, tmp_path):
    assert load_config(overrides=[f"efficiency.pools={value}"])["efficiency"]["pools"] == json.loads(value)
    path = tmp_path / "config.toml"
    path.write_text(f"[efficiency]\npools={value}\n")
    assert load_config(path)["efficiency"]["pools"] == json.loads(value)
    assert load_config()["efficiency"]["pools"] == "real"


@pytest.mark.parametrize("value", ['"other"', "1", "false", "[]"])
def test_invalid_pool_configuration(value, tmp_path):
    with pytest.raises(ValueError, match="efficiency.pools"):
        load_config(overrides=[f"efficiency.pools={value}"])
    path = tmp_path / "config.toml"
    path.write_text(f"[efficiency]\npools={value}\n")
    with pytest.raises(ValueError, match="efficiency.pools"):
        load_config(path)


def test_missing_real_run_names_command(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["efficiency", "--smoke", "--device", "cpu", "--work-dir", str(tmp_path),
              "--set", "embed.cpu_threads=1"])
    assert error.value.code == 2
    assert "llmrank run --setting all-llm --method evidence --k 5 --folds 0" in capsys.readouterr().err


def test_real_efficiency_smoke_trained_model_and_agreement(prepared, tmp_path, monkeypatch):
    cfg = prepared
    embed(cfg, "bge")
    embed(cfg, "bge-v1.5")
    build_dev_cache(cfg)
    stage1(cfg, "all-llm", 5)
    run_evidence(cfg, "all-llm", [0], k=5)
    config = tmp_path / "config.toml"
    config.write_text(to_toml(cfg))
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    precision = torch.get_float32_matmul_precision()
    assert main(["efficiency", "--smoke", "--config", str(config), "--device", "cpu",
                 "--n-values", "1", "4", "8"]) == 0
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert torch.get_float32_matmul_precision() == precision
    root = Path(cfg["runtime"]["work_dir"])
    summary = read_json(root / "efficiency" / "summary.json")
    assert summary["mode"] == "real" and summary["fold"] == 0
    assert summary["agreement"]["fraction_equal"] == 1.0
    assert summary["agreement"]["differing_slots"] == 0
    assert summary["agreement"]["llm_pairs"] == 20 * 8
    assert summary["resident_bytes"] > 0
    assert summary["warmup_query_ids"] == ["q00"]
    assert summary["timed_query_ids"] == ["q01", "q02"]
    frame = pd.read_csv(root / "efficiency" / "timings.csv")
    assert len(frame) == 15 and set(frame.N) == {1, 4, 8} and set(frame.batch_size) == {2048}
    assert all(len(json.loads(runs)) == 2 for runs in frame.runs_seconds)
    assert frame.median_seconds.gt(0).all() and frame.peak_gpu_bytes.isna().all()
    _, _, models, _, splits, arrays, _ = load_sources(cfg)
    evidence = selected_evidence(len(models), 5, arrays["answers"].shape[1])
    evidence.llm_ids = models
    run_dir = root / "runs" / "all-llm" / "evidence-k5-token" / "fold0"
    cfg["stage2"]["head_hidden_dim"] = 17
    model, _, _ = load_trained(cfg, run_dir, models, splits, evidence)
    weights = torch.load(run_dir / "best_trainable.pt", map_location="cpu", weights_only=True)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert torch.equal(parameter, weights[name])
    initial = torch.load(root / "stage1" / "all-llm" / "k5_token" / "joint" / "final_trainable.pt",
                         map_location="cpu", weights_only=True)
    assert torch.equal(model.table.weight, initial["table.weight"])
    cfg["efficiency"].update(warmup_queries=0, timed_queries=1, n_values=[8])
    cached = np.load(root / "evidence" / "dev_pairs.text_ids.npy", mmap_mode="r+")
    cached[0, 3, 0] = -1
    cached.flush()
    second = efficiency(cfg)
    assert second["warmup_query_ids"] == [] and second["timed_query_ids"] == ["q00"]
    assert second["agreement"]["fraction_equal"] == 159 / 160
    assert second["agreement"]["differing_slots"] == 1
