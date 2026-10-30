"""Response-token pretraining, strict pool isolation and resumable updates."""

import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import check_resume_config, save_config
from .evidence import load_sources, not_nrf_pairs, paraphrases, retrieve
from .io import read_json, write_json
from .prefix import EvidencePrefixModel, PairEvidence, configure_stage, trainable_weights
from .recipes import protocol_steps
from .training import capture_rng, query_tokens, restore_rng, setup_runtime, warmup_linear


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def tokenize(tokenizer, queries, response_texts, settings):
    queries = [query_tokens(tokenizer, query, settings["max_query_tokens"]) for query in queries]
    if tokenizer.eos_token_id is None:
        raise ValueError("Response encoding requires EOS")
    responses = {text_id: (tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id])[
        :settings["max_response_tokens"]] for text_id, text in response_texts.items()}
    return queries, responses


def collate_generation(rows, query_tokens, response_tokens, pairs, pad_id, device, *, prefix_tokens):
    sequences = [list(query_tokens[pairs[i, 0]]) + list(response_tokens[pairs[i, 2]]) for i in rows]
    width = max(map(len, sequences))
    inputs = torch.full((len(rows), width), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), width + prefix_tokens), -100, dtype=torch.long)
    mask = torch.zeros_like(labels)
    for j, (i, sequence) in enumerate(zip(rows, sequences)):
        qlen = len(query_tokens[pairs[i, 0]])
        inputs[j, :len(sequence)] = torch.tensor(sequence)
        labels[j, prefix_tokens + qlen:prefix_tokens + len(sequence)] = torch.tensor(sequence[qlen:])
        mask[j, :prefix_tokens + len(sequence)] = 1
    return {key: value.to(device) for key, value in {
        "input_ids": inputs, "labels": labels, "attention_mask": mask,
        "model_indices": torch.tensor(pairs[rows, 1], dtype=torch.long),
        "matching_query_indices": torch.tensor(rows, dtype=torch.long)}.items()}


def token_batches(rows, lengths, token_budget):
    batch, width = [], 0
    for row in rows:
        length = int(lengths[row])
        if length > token_budget:
            raise ValueError("One pair exceeds token_budget")
        if batch and max(width, length) * (len(batch) + 1) > token_budget:
            yield np.asarray(batch, dtype=np.int64)
            batch, width = [], 0
        batch.append(int(row))
        width = max(width, length)
    if batch:
        yield np.asarray(batch, dtype=np.int64)


def make_optimizer(model, settings, total_steps):
    groups = [{"name": name, "params": [parameter], "lr": settings["learning_rate"],
               "weight_decay": settings["weight_decay"]}
              for name, parameter in model.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(groups, betas=tuple(settings["betas"]), eps=settings["eps"])
    warmup = int(settings["warmup_fraction"] * total_steps)

    return optimizer, warmup_linear(optimizer, warmup, total_steps)


def fit(model, settings, pairs, lengths, make_batch, directory, cfg, *, seed,
        resume=False, max_steps=None, after_step=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not len(pairs):
        raise ValueError("Stage 1 requires nonempty targets")
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(pairs)) for _ in range(settings["epochs"])])
    if max_steps is not None:
        order = order[:max_steps * settings["pairs_per_update"]]
    total_steps = math.ceil(len(order) / settings["pairs_per_update"])
    cfg = {**cfg, "stage1": settings, "runtime": {**cfg.get("runtime", {}), "seed": seed}}
    if resume:
        check_resume_config(cfg, directory, ("data", "embed", "model", "evidence", "stage1"))
    save_config(cfg, directory)
    optimizer, scheduler = make_optimizer(model, settings, total_steps)
    device = next(model.parameters()).device
    state = {"step": 0, "pairs_processed": 0, "loss_curves": [],
             "optimizer_groups": [group["name"] for group in optimizer.param_groups]}
    path = directory / "checkpoint.pt"
    if resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["weights"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        restore_rng(saved["rng"], device)
    model.train()
    for step in range(state["step"], total_steps):
        optimizer.zero_grad(set_to_none=True)
        cursor = step * settings["pairs_per_update"]
        chosen = order[cursor:cursor + settings["pairs_per_update"]]
        loss_sum, token_count = 0., 0
        for rows in token_batches(chosen, lengths, settings["token_budget"]):
            batch = make_batch(rows)
            tokens = (batch["labels"][:, 1:] != -100).sum(1)
            losses = model.row_losses(batch)
            if not torch.isfinite(losses).all():
                raise ValueError("Nonfinite training loss")
            sums = losses * tokens
            sums.sum().backward()
            loss_sum += float(sums.detach().sum())
            token_count += int(tokens.sum())
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(token_count)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                settings["max_grad_norm"], error_if_nonfinite=True)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        state.update(step=step + 1, pairs_processed=cursor + len(chosen))
        state["loss_curves"].append({"step": step + 1, "epoch_fraction": state["pairs_processed"] / len(pairs),
                                      "model": "all", "loss": loss_sum / token_count,
                                      "tokens": token_count, "pairs": len(chosen), "learning_rate": learning_rate})
        if (step + 1) % max(1, math.ceil(total_steps / settings["checkpoint_segments"])) == 0 or step + 1 == total_steps:
            atomic_save({"weights": trainable_weights(model),
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": state,
                         "rng": capture_rng(device)}, path)
        if after_step:
            after_step(state)
    atomic_save(trainable_weights(model), directory / "final_trainable.pt")
    pd.DataFrame(state["loss_curves"]).to_csv(directory / "loss_curve.csv", index=False)
    return state


class SmokeTokenizer:
    """Small deterministic vocabulary for download-free smoke execution."""

    bos_token_id, eos_token_id, pad_token_id = 1, 2, 2

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def encode(self, text, add_special_tokens=True):
        ids = [3 + int.from_bytes(hashlib.new("SHA256", json.dumps(word, ensure_ascii=False).encode()).digest()[:4],
                                  "big") % (self.vocab_size - 3) for word in text.split()]
        return ([self.bos_token_id] if add_special_tokens else []) + ids


def load_tokenizer(cfg):
    if cfg["runtime"]["smoke"]:
        return SmokeTokenizer(cfg["stage1"]["smoke"]["vocab_size"])
    from transformers import AutoTokenizer

    settings = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(settings["backbone"], revision=settings["revision"],
                                              local_files_only=settings["local_files_only"])
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_backbone(cfg):
    from transformers import AutoModel, LlamaConfig, LlamaModel

    settings = cfg["model"]
    tokenizer = load_tokenizer(cfg)
    if cfg["runtime"]["smoke"]:
        tiny = cfg["stage1"]["smoke"]
        config = LlamaConfig(hidden_size=tiny["hidden_size"], intermediate_size=tiny["intermediate_size"],
            num_hidden_layers=tiny["layers"], num_attention_heads=tiny["attention_heads"],
            num_key_value_heads=tiny["attention_heads"], vocab_size=tiny["vocab_size"],
            max_position_embeddings=tiny["max_positions"], tie_word_embeddings=True,
            bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id, attention_dropout=0.)
        return LlamaModel(config), tokenizer
    model = AutoModel.from_pretrained(settings["backbone"], revision=settings["revision"],
        local_files_only=settings["local_files_only"], dtype=torch.bfloat16)
    if model.config.hidden_size != settings["hidden_size"]:
        raise ValueError("Backbone hidden size differs from configuration")
    return model, tokenizer


def build_training_cache(directory, cfg, models, selected, discovery, arrays, keep, para, k):
    selected_indices = [models.index(model) for model in selected]
    grid = arrays["answer_ids"][selected_indices]
    if not (directory / "pairs.json").exists():
        save_config(cfg, directory)
        pairs = not_nrf_pairs(grid, keep, discovery["split"].tolist())
        if cfg["runtime"]["smoke"]:
            limit = cfg["stage1"]["smoke"]["pairs_per_llm"]
            pairs = np.concatenate([pairs[pairs[:, 1] == m][:limit] for m in range(len(selected))])
        if not len(pairs):
            raise ValueError("No non-NRF train targets in selected pool")
        texts = np.full((len(pairs), k), -1, np.int32)
        sources = np.full_like(texts, -1)
        if k:
            for model, ids in enumerate(grid):
                rows = np.flatnonzero(pairs[:, 1] == model)
                q = pairs[rows, 0]
                found, attached = retrieve(arrays["answers"], ids,
                    arrays["discovery_queries"][q], arrays["discovery_queries"], discovery.query_id.tolist(),
                    keep, max(k, cfg["evidence"]["k_max"]), target_indices=q, para=para,
                    batch_size=cfg["evidence"]["batch_size"], device=cfg["runtime"]["device"])
                texts[rows], sources[rows] = found[:, :k], attached[:, :k]
        data = {"pairs": pairs, "text_ids": texts, "query_ids": sources}
        for name, values in data.items():
            np.save(directory / (name + ".npy"), values, allow_pickle=False)
        write_json(directory / "pairs.json", {"models": selected, "discovery_query_ids": discovery.query_id.tolist(), "k": k})
    pairs, texts, sources = (np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                             for name in ("pairs", "text_ids", "query_ids"))
    return pairs, texts, sources


def stage1(cfg, setting, k, slot="token", *, resume=False):
    if k not in (0, 3, 5, 10) or (k == 0 and slot == "none"):
        raise ValueError("Use k in {0,3,5,10}; k=0 requires an LLM token")
    root, _, models, discovery, splits, arrays, keep = load_sources(cfg, symmetric=bool(k))
    setup_runtime(threads=cfg["embed"]["cpu_threads"])
    para = (paraphrases(arrays["symmetric"], cfg["evidence"]["paraphrase_threshold"],
                        cfg["evidence"]["batch_size"], cfg["runtime"]["device"]) if k else None)
    stages = protocol_steps(setting, slot, models, splits)
    directory = root / "stage1" / setting / f"k{k}_{slot}"
    results = []
    for stage, selected in stages:
        selected = list(selected)
        if cfg["runtime"]["smoke"]:
            selected = selected[:cfg["stage1"]["smoke"]["llms_per_pool"]]
        if not selected:
            raise ValueError("Selected pool needs LLMs with eligible training evidence")
        destination = directory / stage
        record_path = destination / "run.json"
        if resume and (record_path.exists() or (destination / "checkpoint.pt").exists()):
            check_resume_config(cfg, destination, ("data", "embed", "model", "evidence", "stage1"))
        if (destination / "final_trainable.pt").exists():
            results.append(read_json(record_path))
            continue
        pairs, text_ids, query_ids = build_training_cache(destination / "data", cfg, models, selected,
            discovery, arrays, keep, para, k)
        save_config(cfg, destination)
        write_json(record_path, {"status": "running"})
        seed = cfg["runtime"]["seed"]
        device = cfg["runtime"]["device"]
        setup_runtime(seed, device=device)
        backbone, tokenizer = load_backbone(cfg)
        evidence = PairEvidence(text_ids, query_ids, arrays["answers"], arrays["discovery_queries"], selected) if k else None
        model = EvidencePrefixModel(backbone, selected, tokenizer, cfg["model"], seed,
                                    evidence=evidence, llm_slot=slot).to(device)
        projection = None
        if stage == "step_b" and k:
            projection = torch.load(directory / "step_a" / "final_trainable.pt", map_location="cpu",
                                    weights_only=True)["W.weight"]
        configure_stage(model, stage, projection=projection)
        targets = np.unique(pairs[:, 2])
        with sqlite3.connect(root / "vectors" / "bge" / "texts.sqlite") as database:
            responses = {int(t): database.execute("SELECT text FROM texts WHERE id=?", (int(t),)).fetchone()[0]
                         for t in targets}
        query_tokens, response_tokens = tokenize(tokenizer, discovery["query"], responses, cfg["stage1"])
        lengths = np.array([model.prefix_tokens + len(query_tokens[q]) + len(response_tokens[t]) for q, _, t in pairs])

        def make_batch(rows):
            return collate_generation(rows, query_tokens, response_tokens, pairs, tokenizer.pad_token_id,
                                      device, prefix_tokens=model.prefix_tokens)

        state = fit(model, cfg["stage1"], pairs, lengths, make_batch, destination, cfg, seed=seed,
                    resume=resume and (destination / "checkpoint.pt").exists(),
                    max_steps=cfg["stage1"]["smoke"]["max_steps"] if cfg["runtime"]["smoke"] else None)
        record = {"seed": seed, "setting": setting, "status": "finished",
                  "models": selected, "all_models": models, "stage": stage, "k": k, "slot": slot,
                  "prefix_tokens": model.prefix_tokens, "projection_initialization": model.W_init,
                  "trainable_parameters": [n for n, p in model.named_parameters() if p.requires_grad],
                  "pair_count": len(pairs), "steps": state["step"], "pairs_processed": state["pairs_processed"],
                  "optimizer_groups": state["optimizer_groups"], "smoke": cfg["runtime"]["smoke"]}
        write_json(record_path, record)
        results.append(record)
        del model, backbone
    return results
