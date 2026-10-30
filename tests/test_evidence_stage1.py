import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaModel

from llmrank.cli import main
from llmrank.config import load_config, to_toml
from llmrank.embed import embed
from llmrank.evidence import build_dev_cache, not_nrf_pairs, paraphrases, retrieve
from llmrank.io import read_json
from llmrank.prefix import (EvidencePrefixModel, PairEvidence, configure_stage, initial_tokens,
                            rescale_projection, trainable_weights)
from llmrank.stage1 import (SmokeTokenizer, collate_generation, fit, make_optimizer,
                            protocol_steps, stage1, token_batches, tokenize)


@pytest.fixture
def recipe():
    cfg = load_config()
    torch.set_num_threads(1)
    return cfg


def tiny_model(recipe, k=3, slot="token", llms=None):
    torch.manual_seed(42)
    llms = llms or ["m0", "m1"]
    tokenizer = SmokeTokenizer(32)
    backbone = LlamaModel(LlamaConfig(hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=32, max_position_embeddings=128,
        tie_word_embeddings=True, attention_dropout=0., bos_token_id=1, eos_token_id=2))
    rng = np.random.default_rng(17)
    answers = rng.normal(size=(8, 6)).astype(np.float32)
    queries = rng.normal(size=(6, 6)).astype(np.float32)
    answers /= np.linalg.norm(answers, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    pairs = np.array([[0, 0, 0], [1, 1 % len(llms), 1], [2, 0, 2],
                      [3, 1 % len(llms), 3], [4, 0, 4], [5, 1 % len(llms), 5]], dtype=np.int32)
    text_ids = np.full((len(pairs), k), -1, np.int32)
    qids = np.full_like(text_ids, -1)
    text_ids[:, :min(2, k)] = np.arange(min(2, k))
    qids[:, :min(2, k)] = np.arange(min(2, k))
    evidence = PairEvidence(text_ids, qids, answers, queries, llms) if k else None
    model = EvidencePrefixModel(backbone, llms, tokenizer, recipe["model"], 42,
                                evidence=evidence, llm_slot=slot)
    qt = [[1, 4], [1, 4, 5], [1, 7], [1, 6, 8], [1, 5], [1, 9]]
    rt = {i: [10 + i] * (i % 3 + 1) + [2] for i in range(6)}
    lengths = np.array([model.prefix_tokens + len(qt[q]) + len(rt[t]) for q, _, t in pairs])

    def batch(rows):
        return collate_generation(rows, qt, rt, pairs, 2, "cpu", prefix_tokens=model.prefix_tokens)

    return model, pairs, lengths, batch


def retrieval_inputs():
    answers = np.array([[1., 0.], [1., 0.], [1., 0.], [0., 1.], [-1., 0.]], np.float32)
    ids = np.array([0, 1, 1, 2, 3, 4], np.int32)
    discovery = np.array([[0., 1.], [1., 0.], [1., 0.], [1., 0.], [0., 1.], [-1., 0.]], np.float32)
    qids = ["z", "b", "a", "e", "c", "d"]
    keep = np.array([False, True, True, True, True])
    return answers, ids, discovery, qids, keep


@pytest.mark.parametrize("k", [0, 1, 3, 5, 10])
def test_distinct_topk_nrf_ties_and_sources(k):
    answers, ids, discovery, qids, keep = retrieval_inputs()
    texts, sources = retrieve(answers, ids, np.array([[1., 0.]], np.float32), discovery, qids, keep, k)
    expected = [1, 2, 3, 4][:k] + [-1] * max(0, k - 4)
    assert texts.tolist() == [expected]
    assert sources.tolist() == [[2, 3, 4, 5][:k] + [-1] * max(0, k - 4)]
    assert len(set(texts[texts >= 0])) == min(k, 4)


def test_source_max_cosine_precedes_query_id():
    answers, ids, discovery, qids, keep = retrieval_inputs()
    discovery[2] = [0., 1.]
    _, sources = retrieve(answers, ids, np.array([[1., 0.]], np.float32), discovery, qids, keep, 1)
    assert sources[0, 0] == 1


def test_training_exclusions_and_eligible_source():
    answers, ids, discovery, qids, keep = retrieval_inputs()
    para = np.zeros((6, 6), bool)
    para[3, 2] = True
    texts, sources = retrieve(answers, ids, discovery[[3]], discovery, qids, keep, 5,
                                      target_indices=[3], para=para)
    assert texts.tolist() == [[1, 3, 4, -1, -1]]
    assert sources.tolist() == [[1, 4, 5, -1, -1]]
    para[1, 4] = True
    texts, sources = retrieve(answers, ids, discovery[[1]], discovery, qids, keep, 5,
                                      target_indices=[1], para=para)
    assert texts.tolist() == [[2, 4, -1, -1, -1]]
    assert sources[0, 0] == 3


def test_paraphrase_strict_threshold_and_self_exclusion():
    vectors = np.array([[1., 0.], [1., 0.], [0.89, np.sqrt(1 - .89**2)], [0., 1.]], np.float32)
    result = paraphrases(vectors, .9, 2)
    assert result[0, 1] and not result[0, 2] and not np.diag(result).any()
    assert np.array_equal(result, result.T)
    assert not paraphrases(vectors, 1., 2).any()


def test_targets_keep_refusals_empty_and_exact_nrf_only():
    texts = ["No result found", " No result found ", "", "I do not know", "answer"]
    keep = np.array([t != "No result found" for t in texts])
    ids = np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]], np.int32)
    pairs = not_nrf_pairs(ids, keep, ["train", "train", "train", "train", "val"])
    assert pairs.tolist() == [[1, 0, 1], [2, 0, 2], [3, 0, 3], [0, 1, 4], [1, 1, 3], [2, 1, 2], [3, 1, 1]]


def test_token_init_exact_formula_order_and_seed(recipe):
    embedding = torch.nn.Embedding(32, 8)
    tokenizer = SmokeTokenizer(32)
    ids = ["beta", "alpha"]
    tokens = initial_tokens(embedding, tokenizer, ids, seed=7, base_text="llm", noise_std=.0025)
    base = embedding.weight[tokenizer.encode("llm", add_special_tokens=False)].detach().float().mean(0)
    for i, name in enumerate(ids):
        seed = 7 + int.from_bytes(hashlib.new("SHA256", name.encode()).digest()[:4], "big")
        expected = base + torch.randn(base.shape, generator=torch.Generator().manual_seed(seed)) * .0025
        assert torch.equal(tokens[i], expected)
    reverse = initial_tokens(embedding, tokenizer, ids[::-1], seed=7, base_text="llm", noise_std=.0025)
    assert torch.equal(tokens, reverse.flip(0))
    other = initial_tokens(embedding, tokenizer, ids, seed=8, base_text="llm", noise_std=.0025)
    assert not torch.equal(tokens, other)


def test_projection_normal_initialization_and_rms(recipe, monkeypatch):
    calls = []
    normal = torch.nn.init.normal_

    def observe(tensor, *args, **kwargs):
        if tensor.shape == (64, 6):
            calls.append(kwargs["std"])
        return normal(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.nn.init, "normal_", observe)
    model, _, _, _ = tiny_model(recipe)
    assert calls == [1 / np.sqrt(6)]
    evidence = model.evidence
    sample, record = evidence.fixed_sample(4096)
    assert record["sample_text_ids"] == [0, 1]
    assert record["sample_query_ids"] == [0, 1]
    assert torch.equal(sample[:2], torch.tensor(evidence.queries[:2]))
    assert model.W_init["projected_rms_after"] == pytest.approx(model.W_init["target_embedding_rms"], rel=1e-6)
    torch.manual_seed(81)
    projection = torch.nn.Linear(6, 64, bias=False)
    torch.nn.init.normal_(projection.weight, std=1 / np.sqrt(6))
    before = projection.weight.detach().clone()
    metadata = rescale_projection(projection, sample, model.backbone.get_input_embeddings().weight, 4096)
    torch.testing.assert_close(projection.weight, before * metadata["scale"])
    assert projection.bias is None


def test_fixed_sample_evenly_spaced_per_vector_type():
    n = 5000
    ids = np.arange(n, dtype=np.int32)[:, None]
    answers = np.ones((n, 2), np.float32)
    evidence = PairEvidence(ids, ids[::-1].copy(), answers, answers * 2, ["m"])
    sample, record = evidence.fixed_sample(4096)
    expected = np.linspace(0, n - 1, 4096, dtype=np.int64).tolist()
    assert record["sample_text_ids"] == record["sample_query_ids"] == expected
    assert sample.shape == (8192, 2)
    assert torch.all(sample[:4096] == 2) and torch.all(sample[4096:] == 1)


@pytest.mark.parametrize("k,slot", [(0, "token"), (3, "token"), (5, "token"), (10, "token"),
                                      (3, "none"), (5, "none"), (10, "none")])
def test_layout_masks_labels_and_tied_response_loss(recipe, k, slot):
    model, pairs, _, make_batch = tiny_model(recipe, k, slot)
    batch = make_batch(np.array([0, 1]))
    embeddings = model.inputs_embeds(batch)
    start = int(slot == "token")
    assert embeddings.shape == (*batch["attention_mask"].shape, 64)
    if slot == "token":
        torch.testing.assert_close(embeddings[:, 0], model.table(batch["model_indices"]))
    if k:
        vectors, valid = model.evidence.batch(batch["matching_query_indices"], batch["model_indices"], "cpu")
        torch.testing.assert_close(embeddings[:, start:model.prefix_tokens], model.W(vectors))
        assert torch.equal(batch["attention_mask"][:, start:model.prefix_tokens].bool(), valid)
        assert torch.all(valid[:, :4]) and not torch.any(valid[:, 4:])
    torch.testing.assert_close(embeddings[:, model.prefix_tokens:], model.backbone.get_input_embeddings()(batch["input_ids"]))
    assert torch.all(batch["labels"][:, :model.prefix_tokens + 2] == -100)
    assert batch["labels"][0, model.prefix_tokens + 2:model.prefix_tokens + 4].tolist() == [10, 2]
    assert batch["attention_mask"][0, -2:].tolist() == [0, 0]
    hidden = model.backbone(inputs_embeds=embeddings, attention_mask=batch["attention_mask"]).last_hidden_state
    logits = F.linear(hidden[:, :-1], model.backbone.get_input_embeddings().weight)
    expected = F.cross_entropy(logits.reshape(-1, 32), batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
    torch.testing.assert_close(model(batch), expected)
    model(batch).backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    if slot == "token":
        assert model.table.weight.grad.abs().sum() > 0
    if k:
        assert model.W.weight.grad.abs().sum() > 0


def test_generation_tokenization_limits_and_eos(recipe):
    tokenizer = SmokeTokenizer(32)
    settings = {**recipe["stage1"], "max_response_tokens": 3, "max_query_tokens": 4}
    q, responses = tokenize(tokenizer, ["short", ""], {0: "", 1: "one two three four"}, settings)
    assert q[0][0] == 1 and q[1] == [1]
    assert responses[0] == [2] and len(responses[1]) == 3 and responses[1][-1] != 2
    with pytest.raises(ValueError, match="without truncation"):
        tokenize(tokenizer, ["a b c d"], {}, settings)


@pytest.mark.parametrize("stage,llms,expected", [("joint", ["old", "new"], {"table.weight", "W.weight"}),
    ("step_a", ["old"], {"table.weight", "W.weight"}), ("step_b", ["new"], {"table.weight"})])
def test_protocol_trainable_parameters_and_updates(recipe, tmp_path, stage, llms, expected):
    model, pairs, lengths, batch = tiny_model(recipe, llms=llms)
    projection = model.W.weight.detach().clone() + .01 if stage == "step_b" else None
    configure_stage(model, stage, projection=projection)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == expected
    before = trainable_weights(model)
    settings = {**recipe["stage1"], "pairs_per_update": 2}
    fit(model, settings, pairs, lengths, batch, tmp_path, {}, seed=42, max_steps=2)
    assert not torch.equal(before["table.weight"], model.table.weight)
    assert all(not torch.equal(before["table.weight"][i], model.table.weight[i]) for i in range(len(llms)))
    if stage == "step_b":
        assert torch.equal(before["W.weight"], model.W.weight)
        assert model.llm_ids == ["new"]
    else:
        assert not torch.equal(before["W.weight"], model.W.weight)


def test_protocol_pool_plan_and_invalid_prefix(recipe):
    splits = {"existing_llms": ["old"], "new_llms": ["new"]}
    assert protocol_steps("all-llm", "token", ["old", "new"], splits) == [("joint", ["old", "new"])]
    assert protocol_steps("new-llm", "token", ["old", "new"], splits) == [("step_a", ["old"]), ("step_b", ["new"])]
    assert protocol_steps("all-llm", "none", ["old", "new"], splits) == [("step_a", ["old"])]
    with pytest.raises(ValueError, match="prefix"):
        tiny_model(recipe, 0, "none")
    model, _, _, _ = tiny_model(recipe)
    with pytest.raises(ValueError, match="Step A"):
        configure_stage(model, "step_b")


@pytest.mark.parametrize("k,slot,stage", [(0, "token", "joint"), (3, "token", "joint"),
                                           (3, "token", "step_b"), (5, "none", "step_a")])
def test_checkpoint_resume_equivalence(recipe, tmp_path, k, slot, stage):
    settings = {**recipe["stage1"], "pairs_per_update": 2, "token_budget": 32}
    model, pairs, lengths, batch = tiny_model(recipe, k, slot)
    projection = model.W.weight.detach().clone() if stage == "step_b" else None
    configure_stage(model, stage, projection=projection)
    full = fit(model, settings, pairs, lengths, batch, tmp_path / "full", {}, seed=7)
    expected = trainable_weights(model)
    partial, pairs, lengths, batch = tiny_model(recipe, k, slot)
    configure_stage(partial, stage, projection=projection)

    def interrupt(state):
        if state["step"] == 2:
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        fit(partial, settings, pairs, lengths, batch, tmp_path / "resumed", {}, seed=7, after_step=interrupt)
    restored, pairs, lengths, batch = tiny_model(recipe, k, slot)
    configure_stage(restored, stage, projection=projection)
    actual = fit(restored, settings, pairs, lengths, batch, tmp_path / "resumed", {}, seed=7, resume=True)
    assert full == actual
    for name, weight in trainable_weights(restored).items():
        assert torch.equal(weight, expected[name])
    with pytest.raises(ValueError, match="configuration changed"):
        fit(restored, {**settings, "learning_rate": .02}, pairs, lengths, batch, tmp_path / "resumed", {}, seed=7, resume=True)


def test_accumulation_token_mean_independent_of_microbatch(recipe, tmp_path):
    values = []
    for budget in (30, 8192):
        model, pairs, lengths, batch = tiny_model(recipe)
        configure_stage(model, "joint")
        settings = {**recipe["stage1"], "token_budget": budget, "pairs_per_update": 6}
        fit(model, settings, pairs, lengths, batch, tmp_path / str(budget), {}, seed=42, max_steps=1)
        values.append(trainable_weights(model))
    for name in values[0]:
        torch.testing.assert_close(values[0][name], values[1][name], atol=2e-7, rtol=2e-5)


def test_token_budget_and_scheduler(recipe):
    rows = np.arange(4)
    batches = list(token_batches(rows, [3, 7, 4, 5], 14))
    assert [r.tolist() for r in batches] == [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="exceeds"):
        list(token_batches(rows, [3, 7, 4, 15], 14))
    model, _, _, _ = tiny_model(recipe)
    configure_stage(model, "joint")
    opt, schedule = make_optimizer(model, recipe["stage1"], 100)
    assert opt.param_groups[0]["lr"] == 0
    for _ in range(3):
        opt.step()
        schedule.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(.001)
    for _ in range(97):
        opt.step()
        schedule.step()
    assert opt.param_groups[0]["lr"] == 0


def test_dev_cache_and_symmetric_embedding_cli(prepared, tmp_path):
    embed(prepared, "bge")
    record = build_dev_cache(prepared)
    assert record == build_dev_cache(prepared)
    root = Path(prepared["runtime"]["work_dir"])
    ids = np.load(root / "evidence" / "dev_pairs.text_ids.npy")
    sources = np.load(root / "evidence" / "dev_pairs.query_ids.npy")
    assert ids.shape == (20, 8, 10)
    assert np.array_equal(ids >= 0, sources >= 0)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(to_toml(prepared))
    assert main(["embed", "--encoder", "bge-v1.5", "--config", str(cfg_path)]) == 0
    assert main(["evidence", "--k-max", "10", "--config", str(cfg_path)]) == 0
    from llmrank.config import load_config
    symmetric = load_config(root / "vectors" / "bge-v1.5" / "effective_config.toml")
    assert symmetric["embed"]["bge-v1.5"]["query_prefix"] == ""
    assert symmetric["embed"]["bge-v1.5"]["revision"] == "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
    assert not (root / "vectors" / "bge-v1.5" / "answers.npy").exists()
    prepared["evidence"]["k_max"] = 5
    assert build_dev_cache(prepared) == record



@pytest.mark.parametrize("setting,k,slot", [("all-llm", 3, "token"), ("new-llm", 5, "token"),
    ("new-llm", 0, "token"), ("all-llm", 5, "none")])
def test_stage1_smoke_end_to_end_and_resume(prepared, tmp_path, setting, k, slot):
    embed(prepared, "bge")
    if k:
        embed(prepared, "bge-v1.5")
    config = tmp_path / "config.toml"
    config.write_text(to_toml(prepared))
    assert main(["stage1", "--setting", setting, "--k", str(k), "--llm-slot", slot,
                 "--config", str(config), "--smoke", "--seed", "42"]) == 0
    records = stage1(prepared, setting, k, slot, resume=True)
    assert all(r["status"] == "finished" and r["steps"] <= 2 for r in records)
    assert records == stage1(prepared, setting, k, slot, resume=True)
    root = Path(prepared["runtime"]["work_dir"]) / "stage1" / setting / f"k{k}_{slot}"
    weights = [torch.load(root / r["stage"] / "final_trainable.pt", weights_only=True) for r in records]
    assert all(set(w) == ({"table.weight"} if k == 0 else {"W.weight"} if slot == "none"
                         else {"table.weight", "W.weight"}) for w in weights)
    if len(records) == 2 and k:
        assert torch.equal(weights[0]["W.weight"], weights[1]["W.weight"])
        assert records[1]["trainable_parameters"] == ["table.weight"]
        assert not set(records[0]["models"]) & set(records[1]["models"])
    for record in records:
        assert (root / record["stage"] / "loss_curve.csv").exists()
    assert stage1(prepared, setting, k, slot) == records
    changed = copy.deepcopy(prepared)
    changed["stage1"]["learning_rate"] *= 2
    assert stage1(changed, setting, k, slot) == records
    with pytest.raises(ValueError, match="configuration changed"):
        stage1(changed, setting, k, slot, resume=True)
