from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from llmrank.cli import main
from llmrank.config import load_config, to_toml
from llmrank.embed import embed
from llmrank.initialization import canonical_initial_state
from llmrank.io import read_json
from llmrank.neural_ndcg import neural_ndcg
from llmrank.prefix import PairEvidence, initial_tokens
from llmrank.ranking import fold_frames, load_stage1, run_evidence
from llmrank.recipes import recipe_name
from llmrank.run import load_metadata
from llmrank.stage1 import load_backbone, stage1
from llmrank.stage2 import (AnswerRateSlot, EvidenceStage2Model, cached_list_backward,
    encode_queries, epoch_batches, fit, make_optimizer, pair_batch, score_frame,
    standardise_answer_rates, trainable_state)


def straightforward_loss(scores, labels):
    results = []
    for values, truth in zip(scores, labels):
        keep = truth >= 0
        values, truth = values[keep], truth[keep]
        n = len(values)
        if not n or truth.max() == 0:
            continue
        costs = torch.stack([sum((value - other).abs() for other in values) for value in values])
        rows = torch.stack([(n - 1 - 2 * rank) * values - costs for rank in range(n)])
        permutation = rows.softmax(-1)
        for _ in range(50):
            permutation = permutation / permutation.sum(0, keepdim=True).clamp_min(1e-10)
            permutation = permutation / permutation.sum(1, keepdim=True).clamp_min(1e-10)
            if max((permutation.sum(0) - 1).abs().max(), (permutation.sum(1) - 1).abs().max()) < 1e-6:
                break
        discounts = torch.tensor([1 / np.log2(rank + 2) for rank in range(n)], dtype=scores.dtype)
        results.append(-((permutation @ truth) * discounts).sum() /
                       ((truth.sort(descending=True).values * discounts).sum() + 1e-10))
    return torch.stack(results).mean() if results else scores.sum() * 0


@pytest.mark.parametrize("scores,labels", [([[.2, -.3, 1.]], [[0., 2., 1.]]),
    ([[1., 1., 1.]], [[2., 1., 0.]]), ([[5., -2., 99., 100.]], [[1., 2., -1., -1.]]),
    ([[.2, 2., -.4], [1., 2., 3.]], [[2., 0., 1.], [0., 0., 0.]]),
    ([[.1, .2]], [[-1., -1.]])])
def test_neural_ndcg_straightforward(scores, labels):
    scores = torch.tensor(scores, requires_grad=True)
    labels = torch.tensor(labels)
    actual, expected = neural_ndcg(scores, labels), straightforward_loss(scores, labels)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    actual_gradient, = torch.autograd.grad(actual, scores)
    expected_gradient, = torch.autograd.grad(expected, scores)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-6, rtol=2e-5)
    assert torch.isfinite(actual_gradient).all()


@pytest.mark.parametrize("dropout", [0., .25])
def test_cached_backward_matches_complete_list_and_rng(dropout):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Dropout(dropout), nn.Linear(8, 1))
    inputs = torch.randn(7, 3)
    labels = torch.tensor([2., 1., 0., 0., 1., 2., 0.])
    clone = deepcopy(model)
    initial_rng = torch.get_rng_state()
    chunks = [clone(inputs[start:start + 2]).flatten() for start in range(0, len(inputs), 2)]
    expected_loss = neural_ndcg(torch.cat(chunks)[None], labels[None])
    expected_loss.backward()
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(initial_rng)
    loss = cached_list_backward(model, lambda start, end: model(inputs[start:end]).flatten(), labels, 2, {})
    assert loss == pytest.approx(float(expected_loss.detach()))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    for a, b in zip(model.parameters(), clone.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=2e-5)
    if not dropout:
        direct = deepcopy(model)
        direct.zero_grad()
        neural_ndcg(direct(inputs).flatten()[None], labels[None]).backward()
        for a, b in zip(model.parameters(), direct.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=2e-5)


def tiny_ranking(k=3, slot="token", train_tokens=False):
    cfg = load_config(smoke=True, overrides=["embed.cpu_threads=1"])
    torch.set_num_threads(1)
    torch.manual_seed(42)
    backbone, tokenizer = load_backbone(cfg)
    models = ["m0", "m1", "m2"]
    rng = np.random.default_rng(42)
    arrays = rng.normal(size=(5, 6)).astype(np.float32)
    ids = np.full((3, 3, k), -1, np.int32)
    if k:
        ids[..., 0] = 1
    evidence = PairEvidence(ids, ids.copy(), arrays, arrays, models) if k else None
    tokens = initial_tokens(backbone.get_input_embeddings(), tokenizer, models, seed=42,
                             base_text="llm", noise_std=.0025)
    affine = AnswerRateSlot(torch.tensor([-1., 0., 1.]), tokens.mean(0), 42, .0025) if slot == "answer-rate" else None
    projection = torch.tensor(rng.normal(size=(64, 6)), dtype=torch.float32) if k else None
    model = EvidenceStage2Model(backbone, models, tokens, projection, cfg["stage2"], evidence=evidence,
                               llm_slot=slot, train_tokens=train_tokens, affine=affine)
    rows = pd.DataFrame({"query_id": np.repeat(["q0", "q1", "q2"], 3),
                         "query": np.repeat(["first query", "second", "third longer query"], 3),
                         "model": models * 3, "label": [2, 0, 1, 0, 2, 1, 1, 0, 2], "fold": [1] * 6 + [4] * 3})
    cache = encode_queries(tokenizer, rows["query"], 128)
    indices = {"q0": 0, "q1": 1, "q2": 2}
    return cfg, model, tokenizer, rows, cache, indices


@pytest.mark.parametrize("k,slot,train_tokens,groups", [
    (5, "token", False, ["lora_head", "W"]), (5, "token", True, ["lora_head", "tokens", "W"]),
    (0, "token", False, ["lora_head"]), (5, "none", False, ["lora_head", "W"]),
    (5, "answer-rate", False, ["lora_head", "answer_rate_affine", "W"])])
def test_optimizer_groups_and_prefix(k, slot, train_tokens, groups):
    cfg, model, tokenizer, rows, cache, indices = tiny_ranking(k, slot, train_tokens)
    optimizer, scheduler = make_optimizer(model, cfg["stage2"], 2, 10)
    assert [g["name"] for g in optimizer.param_groups] == groups
    named = {id(p): name for name, p in model.named_parameters()}
    seen = []
    for group in optimizer.param_groups:
        assert group["initial_lr"] == (2e-5 if group["name"] == "lora_head" else 1e-3)
        assert group["weight_decay"] == (.01 if group["name"] == "lora_head" else 0.)
        seen.extend(named[id(p)] for p in group["params"])
    assert len(seen) == len(set(seen))
    assert set(seen) == set(trainable_state(model))
    assert optimizer.param_groups[0]["lr"] == 0
    optimizer.step()
    scheduler.step()
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == 2e-5
    batch = pair_batch(model, tokenizer, rows.iloc[:3], cache, indices)
    embedded = model.inputs_embeds(batch)
    assert embedded.shape[1] == batch["input_ids"].shape[1] + (slot != "none") + 2 * k
    assert batch["query_indices"].tolist() == [embedded.shape[1] - 1] * 3
    if k:
        start = int(slot != "none")
        assert batch["attention_mask"][:, start:start + 2].eq(1).all()
        assert batch["attention_mask"][:, start + 2:start + 2 * k].eq(0).all()
    else:
        assert model.evidence is None and not hasattr(model, "W") and model.prefix_tokens == 1
    if slot == "none":
        assert not hasattr(model, "table")


def test_answer_rate_existing_population_and_slot():
    models = ["a", "b", "c"]
    stats = pd.DataFrame({"model": models, "answer_rate": [.2, .4, 1.]})
    z, record = standardise_answer_rates(stats, models, ["b", "a"])
    assert record["mean"] == pytest.approx(.3) and record["std"] == pytest.approx(.1)
    torch.testing.assert_close(z, torch.tensor([-1., 1., 7.]))
    slot = AnswerRateSlot(z, torch.ones(4), 7, .0025)
    expected = torch.randn(4, generator=torch.Generator().manual_seed(7)) * .0025
    torch.testing.assert_close(slot.w, expected)
    torch.testing.assert_close(slot(torch.tensor([0, 2])), torch.stack([1 - expected, 1 + 7 * expected]))
    assert set(dict(slot.named_parameters())) == {"w", "b"}
    stats.loc[2, "answer_rate"] = .5
    changed, _ = standardise_answer_rates(stats, models, ["a", "b"])
    torch.testing.assert_close(z[:2], changed[:2])


def test_canonical_initialization_is_rng_and_thread_independent(tmp_path):
    cfg, model, tokenizer, _, _, _ = tiny_ranking(5)
    embedding = model.backbone.get_input_embeddings()
    before = torch.get_rng_state()
    values = canonical_initial_state(embedding, tokenizer, model.llm_ids, model.evidence, cfg["model"],
                                     7, cfg["stage2"]["initialization_environment"], tmp_path)
    assert torch.equal(before, torch.get_rng_state())
    torch.manual_seed(123)
    torch.set_num_threads(2)
    repeated = canonical_initial_state(embedding, tokenizer, model.llm_ids, model.evidence, cfg["model"],
                                       7, cfg["stage2"]["initialization_environment"], tmp_path)
    torch.set_num_threads(1)
    assert torch.equal(values["tokens"], repeated["tokens"]) and torch.equal(values["W"], repeated["W"])
    assert values["info"]["projected_rms_after"] == pytest.approx(values["info"]["target_embedding_rms"], rel=2e-6)
    expected = initial_tokens(embedding, tokenizer, model.llm_ids, seed=7, base_text="llm", noise_std=.0025)
    torch.testing.assert_close(values["tokens"], expected, atol=3e-9, rtol=0)


def test_patience_best_restore_and_no_pretraining_updates(tmp_path, monkeypatch):
    cfg, model, tokenizer, rows, cache, indices = tiny_ranking(5, train_tokens=True)
    settings = {**cfg["stage2"], "max_epochs": 6}
    scores = iter([.7, .6, .7])
    monkeypatch.setattr("llmrank.stage2.validate", lambda *args: next(scores))
    before = trainable_state(model)
    observed = []
    state = fit(model, tokenizer, rows.iloc[:6], rows.iloc[6:], settings, tmp_path, {}, seed=7,
                ties={m: i for i, m in enumerate(model.llm_ids)}, query_cache=cache, query_indices=indices,
                after_epoch=lambda state: observed.append(trainable_state(model)))
    assert state["epoch"] == 3 and state["best_epoch"] == 1 and state["bad_epochs"] == 2
    for name, value in trainable_state(model).items():
        assert torch.equal(value, observed[0][name])
    assert not torch.equal(before["table.weight"], model.table.weight)
    assert not torch.equal(before["W.weight"], model.W.weight)


def test_resume_matches_uninterrupted_training(tmp_path):
    def execute(path, *, resume=False, interrupt=False, learning_rate=None):
        cfg, model, tokenizer, rows, cache, indices = tiny_ranking(3)
        settings = {**cfg["stage2"], "max_epochs": 3}
        if learning_rate is not None:
            settings["learning_rate"] = learning_rate

        def callback(state):
            if interrupt:
                raise RuntimeError("interrupted")

        state = fit(model, tokenizer, rows.iloc[:6], rows.iloc[6:], settings, path, {}, seed=7,
                    ties={m: i for i, m in enumerate(model.llm_ids)}, query_cache=cache, query_indices=indices,
                    resume=resume, after_epoch=callback)
        return state, trainable_state(model)

    expected, weights = execute(tmp_path / "full")
    with pytest.raises(RuntimeError, match="interrupted"):
        execute(tmp_path / "resume", interrupt=True)
    actual, resumed = execute(tmp_path / "resume", resume=True)
    assert actual["best_epoch"] == expected["best_epoch"]
    for name, value in weights.items():
        assert torch.equal(value, resumed[name])
    for a, b in zip(actual["history"], expected["history"]):
        assert a["train_loss"] == b["train_loss"] and a["val_ndcg@10"] == b["val_ndcg@10"]
    with pytest.raises(ValueError, match="configuration changed"):
        execute(tmp_path / "resume", resume=True, learning_rate=.02)
    np.testing.assert_array_equal(epoch_batches(9, 7, 2), np.random.default_rng([7, 2]).permutation(9))


@pytest.mark.parametrize("setting,k,slot,no_stage1", [
    ("all-llm", 5, "token", False), ("all-llm", 5, "token", True),
    ("new-llm", 0, "token", False), ("new-llm", 3, "token", False),
    ("new-llm", 5, "token", False), ("new-llm", 10, "token", False),
    ("new-llm", 5, "none", False), ("new-llm", 5, "answer-rate", False)])
def test_cli_smoke_all_recipes(prepared, tmp_path, setting, k, slot, no_stage1):
    embed(prepared, "bge")
    if k and not no_stage1:
        embed(prepared, "bge-v1.5")
    config_path = tmp_path / "ranking.toml"
    config_path.write_text(to_toml(prepared))
    if not no_stage1:
        source_slot = "token" if slot == "answer-rate" else slot
        assert main(["stage1", "--setting", setting, "--k", str(k), "--llm-slot", source_slot,
                     "--config", str(config_path), "--smoke"]) == 0
    arguments = ["run", "--method", "evidence", "--setting", setting, "--k", str(k), "--llm-slot", slot,
                 "--config", str(config_path), "--smoke"] + (["--no-stage1"] if no_stage1 else [])
    assert main(arguments) == 0
    root, queries, models, _, splits = load_metadata(prepared)
    name = recipe_name(setting, k, slot, no_stage1)
    saved = []
    for fold in range(prepared["data"]["folds"]):
        directory = root / "runs" / setting / name / f"fold{fold}"
        record = read_json(directory / "run.json")
        assert record["status"] == "finished"
        assert record["seeds"] == [42]
        assert record["best_epoch"] in (1, 2)
        predictions = pd.read_parquet(directory / "predictions.parquet")
        assert not (directory / "test_predictions.parquet").exists()
        assert not (directory / "validation_predictions.parquet").exists()
        test_queries = queries[queries.fold.eq(fold)]
        assert len(predictions) == len(test_queries) * len(models)
        assert predictions.seed.eq(42).all() and set(predictions.model) == set(models)
        assert set(predictions.query_id) == set(test_queries.query_id)
        partitions = record["partitions"]
        train, val, slate, all_test, _, _ = fold_frames(prepared, setting, fold, root, queries, models, splits)
        assert "label" not in slate and "label" not in all_test
        if setting == "new-llm":
            assert set(train.model) == set(val.model) == set(splits["existing_llms"])
            assert partitions["train"]["models"] == sorted(splits["existing_llms"])
        assert not set(train.query_id) & set(test_queries.query_id)
        assert not set(val.query_id) & set(test_queries.query_id)
        weights = torch.load(directory / "best_trainable.pt", weights_only=True)
        assert ("table.weight" in weights) == no_stage1
        assert ("W.weight" in weights) == bool(k)
        assert {g["name"] for g in record["optimizer_groups"]} == (
            {"lora_head"} | ({"W"} if k else set()) | ({"tokens"} if no_stage1 else set()) |
            ({"answer_rate_affine"} if slot == "answer-rate" else set()))
        if slot == "answer-rate":
            stats = pd.read_parquet(root / "prepared" / "llm_stats.parquet").set_index("model")
            rates = stats.loc[splits["existing_llms"], "answer_rate"].to_numpy()
            assert record["initialization"]["answer_rate"]["mean"] == pytest.approx(rates.mean())
            assert record["initialization"]["answer_rate"]["std"] == pytest.approx(rates.std())
        saved.append(record)
    assert main(arguments + ["--resume"]) == 0
    assert saved == [read_json(root / "runs" / setting / name / f"fold{f}" / "run.json")
                     for f in range(prepared["data"]["folds"])]
    assert main(["evaluate", "--setting", setting, "--reference", name, "--config", str(config_path), "--smoke"]) == 0
    report = read_json(root / "eval" / setting / "summary.json")
    assert set(report["pools"]) == ({"all-llm", "new-only"} if setting == "new-llm" else {"all-llm"})
    for pool in report["pools"].values():
        assert name in pool["methods"]


@pytest.mark.parametrize("setting,k,slot,no_stage1", [("new-llm", 5, "token", True),
    ("all-llm", 3, "token", False), ("all-llm", 5, "none", False),
    ("new-llm", 0, "none", False), ("new-llm", 3, "answer-rate", False)])
def test_invalid_recipes(setting, k, slot, no_stage1):
    with pytest.raises(ValueError):
        recipe_name(setting, k, slot, no_stage1)


def test_missing_stage1_is_clear(prepared):
    embed(prepared, "bge")
    embed(prepared, "bge-v1.5")
    with pytest.raises(ValueError, match="Missing Stage 1 artifacts.*stage1 --setting new-llm --k 5"):
        run_evidence(prepared, "new-llm", [0])


def test_training_never_reads_test_or_new_labels(prepared, monkeypatch):
    root, queries, models, _, splits = load_metadata(prepared)
    calls = []
    from llmrank.run import read_labels as read

    def checked(path, folds, candidates):
        calls.append((list(folds), list(candidates)))
        assert 0 not in folds
        assert set(candidates) == set(splits["existing_llms"])
        return read(path, folds, candidates)

    monkeypatch.setattr("llmrank.ranking.read_labels", checked)
    train, val, test, all_test, validation_fold, _ = fold_frames(prepared, "new-llm", 0, root,
                                                              queries, models, splits)
    assert len(calls) == 2 and calls[1][0] == [validation_fold]
    assert not set(train.fold) & {0, validation_fold}
    assert val.fold.eq(validation_fold).all() and test.fold.eq(0).all()
    assert "label" not in all_test


def test_stage1_transfer_joins_tokens_and_preserves_projection(prepared):
    embed(prepared, "bge")
    embed(prepared, "bge-v1.5")
    stage1(prepared, "new-llm", 3)
    from llmrank.evidence import load_sources
    _, _, models, _, splits, _, _ = load_sources(prepared, symmetric=True)
    tokens, projection = load_stage1(prepared, "new-llm", 3, "token", models, splits)
    root = Path(prepared["runtime"]["work_dir"]) / "stage1" / "new-llm" / "k3_token"
    for stage in ("step_a", "step_b"):
        record = read_json(root / stage / "run.json")
        weights = torch.load(root / stage / "final_trainable.pt", weights_only=True)
        assert torch.equal(weights["W.weight"], projection)
        for i, name in enumerate(record["models"]):
            assert torch.equal(tokens[models.index(name)], weights["table.weight"][i])


def test_cli_nondefault_seed_and_partial_fold_resume(cfg, tmp_path, monkeypatch):
    from llmrank.data.download import download
    from llmrank.data.prepare import prepare
    for section, key in (("runtime", "seed"), ("data", "seed"), ("embed", "seed"), ("metrics", "bootstrap_seed")):
        cfg[section][key] = 7
    download(cfg)
    prepare(cfg)
    embed(cfg, "bge")
    embed(cfg, "bge-v1.5")
    path = tmp_path / "seed.toml"
    path.write_text(to_toml(cfg))
    assert main(["stage1", "--setting", "all-llm", "--k", "5", "--config", str(path), "--seed", "7"]) == 0
    original = fit

    def interrupted(*args, **kwargs):
        def interrupt(state):
            raise RuntimeError("interrupted")
        return original(*args, **kwargs, after_epoch=interrupt)

    monkeypatch.setattr("llmrank.ranking.fit", interrupted)
    args = ["run", "--method", "evidence", "--setting", "all-llm", "--config", str(path), "--seed", "7"]
    with pytest.raises(RuntimeError, match="interrupted"):
        main(args)
    root = Path(cfg["runtime"]["work_dir"])
    partial = root / "runs" / "all-llm" / "evidence-k5-token" / "fold0"
    assert read_json(partial / "run.json")["status"] == "running"
    assert (partial / "checkpoint.pt").is_file() and not (partial / "predictions.parquet").exists()
    monkeypatch.setattr("llmrank.ranking.fit", original)
    assert main(args + ["--resume"]) == 0
    assert main(["evaluate", "--setting", "all-llm", "--config", str(path), "--seed", "7"]) == 0
    assert pd.read_parquet(partial / "predictions.parquet").seed.eq(7).all()
    assert main(args) == 0
    changed = deepcopy(cfg)
    changed["stage2"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match="configuration changed"):
        run_evidence(changed, "all-llm", [0], resume=True)


@pytest.mark.parametrize("k,slot", [(0, "token"), (5, "token"), (5, "none")])
def test_readout_is_last_query_token_with_padding(k, slot):
    _, model, tokenizer, rows, cache, indices = tiny_ranking(k, slot)
    model.eval()
    batch = pair_batch(model, tokenizer, rows.iloc[[0, 3, 6]], cache, indices)
    expected = [model.prefix_tokens + len(cache[text]) - 1 for text in rows.iloc[[0, 3, 6]]["query"]]
    assert batch["query_indices"].tolist() == expected
    assert expected[1] < batch["attention_mask"].shape[1] - 1
    hidden, pooled = [], []
    hook = model.backbone.register_forward_hook(lambda module, args, output: hidden.append(output.last_hidden_state))
    head_hook = model.head.register_forward_pre_hook(lambda module, args: pooled.append(args[0]))
    try:
        with torch.no_grad():
            model(batch)
    finally:
        hook.remove()
        head_hook.remove()
    torch.testing.assert_close(pooled[0], hidden[0][torch.arange(3), expected].float())


def test_cached_backbone_gradients_with_checkpointed_dropout():
    cfg, model, tokenizer, rows, cache, indices = tiny_ranking(3)
    model.train()
    direct = deepcopy(model)
    chosen = rows.iloc[:3]

    def forward(current, start, end):
        return current(pair_batch(current, tokenizer, chosen.iloc[start:end], cache, indices))

    labels = torch.tensor(chosen.label.to_numpy())
    rng = torch.get_rng_state()
    full_scores = torch.cat([forward(direct, start, start + 2) for start in range(0, 3, 2)])
    neural_ndcg(full_scores[None], labels[None]).backward()
    torch.set_rng_state(rng)
    cached_list_backward(model, lambda start, end: forward(model, start, end), labels, 2, cfg["stage2"]["loss"])
    direct_parameters = dict(direct.named_parameters())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter.grad, direct_parameters[name].grad, atol=5e-7, rtol=2e-5)


@pytest.mark.parametrize("slot", ["token", "none", "answer-rate"])
def test_eval_scoring_preserves_rng(slot):
    import random
    from llmrank.training import capture_rng

    _, model, tokenizer, rows, cache, indices = tiny_ranking(5, slot)
    state = capture_rng(torch.device("cpu"))
    predictions = score_frame(model, tokenizer, rows.drop(columns="label"), 2048, cache, indices)
    assert len(predictions) == len(rows)
    assert state["python"] == random.getstate()
    assert all(np.array_equal(a, b) for a, b in zip(state["numpy"], capture_rng(torch.device("cpu"))["numpy"]))
    assert torch.equal(state["torch"], torch.get_rng_state())
