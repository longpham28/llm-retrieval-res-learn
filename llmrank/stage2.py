"""Scalar evidence ranking, full-list training and resumable epoch checkpoints."""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import check_resume_config, save_config
from .metrics import ndcg_rows
from .neural_ndcg import neural_ndcg
from .stage1 import atomic_save
from .training import capture_rng, query_tokens, restore_rng, warmup_linear


def standardise_answer_rates(stats, llm_ids, existing):
    if (len(set(llm_ids)) != len(llm_ids) or not existing or len(set(existing)) != len(existing)
            or not set(existing) <= set(llm_ids) or set(stats.model) != set(llm_ids)
            or stats.model.duplicated().any()):
        raise ValueError("Unique aligned statistics and an existing pool required")
    rates = stats.set_index("model").loc[llm_ids, "answer_rate"].to_numpy(dtype=np.float64)
    if not np.isfinite(rates).all() or ((rates < 0) | (rates > 1)).any():
        raise ValueError("Finite answer rates in [0,1] required")
    training = rates[pd.Index(llm_ids).get_indexer(sorted(existing))]
    mean, std = float(training.mean()), float(training.std(ddof=0))
    if std <= 0:
        raise ValueError("Positive existing-pool answer-rate standard deviation required")
    z = torch.tensor((rates - mean) / std, dtype=torch.float32)
    return z, {"mean": mean, "std": std, "ddof": 0, "existing_llms": sorted(existing)}


class AnswerRateSlot(nn.Module):
    def __init__(self, z, base, seed, noise_std):
        super().__init__()
        self.register_buffer("z", z.detach().float().clone())
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.w = nn.Parameter(torch.randn(base.shape, generator=generator) * noise_std)
        self.b = nn.Parameter(base.detach().float().clone())

    def forward(self, indices):
        return self.z[indices, None] * self.w + self.b


class Stage2Model(nn.Module):
    def __init__(self, backbone, settings):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from peft.import_utils import is_torchao_available
        from peft.tuners.lora.layer import dispatch_default

        backbone.requires_grad_(False)
        backbone.config.use_cache = False
        lora = LoraConfig(r=settings["lora_r"], lora_alpha=settings["lora_alpha"],
                          lora_dropout=settings["lora_dropout"], target_modules=settings["lora_target_modules"])
        try:
            is_torchao_available()
        except ImportError:
            lora._register_custom_module({nn.Linear: dispatch_default})
        self.backbone = get_peft_model(backbone, lora, autocast_adapter_dtype=True)
        if settings["gradient_checkpointing"]:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # The temporary head keeps the random draw sequence identical.
        self.head = nn.Sequential(nn.Linear(backbone.config.hidden_size, settings["head_hidden_dim"]),
                                  nn.GELU(), nn.Dropout(settings["head_dropout"]),
                                  nn.Linear(settings["head_hidden_dim"], 3))
        self.head[-1] = nn.Linear(settings["head_hidden_dim"], 1)

    def forward(self, batch):
        hidden = self.backbone(inputs_embeds=self.inputs_embeds(batch),
                               attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
        pooled = hidden[torch.arange(len(hidden), device=hidden.device), batch["query_indices"]].float()
        return self.head(pooled).squeeze(-1)


class EvidenceStage2Model(Stage2Model):
    def __init__(self, backbone, llm_ids, tokens, projection, settings, *, evidence=None,
                 llm_slot="token", train_tokens=False, affine=None):
        super().__init__(backbone, settings)
        self.llm_ids, self.evidence, self.llm_slot = list(llm_ids), evidence, llm_slot
        self.id_to_index = {m: i for i, m in enumerate(llm_ids)}
        self.k = evidence.k if evidence is not None else 0
        self.prefix_tokens = int(llm_slot != "none") + 2 * self.k
        if not self.prefix_tokens:
            raise ValueError("A nonempty prefix required")
        if llm_slot == "token":
            if tokens.shape != (len(llm_ids), backbone.config.hidden_size) or not torch.isfinite(tokens).all():
                raise ValueError("Finite aligned tokens required")
            self.table = nn.Embedding.from_pretrained(tokens.detach().float().clone(), freeze=not train_tokens)
        elif llm_slot == "answer-rate" and affine is not None:
            self.table = affine
        elif llm_slot != "none":
            raise ValueError("Unknown or missing LLM slot")
        if self.k:
            self.W = nn.Linear(evidence.answers.shape[1], backbone.config.hidden_size, bias=False)
            if not train_tokens and llm_slot in ("token", "none"):
                # The normal draw fixes the subsequent dropout RNG stream.
                nn.init.normal_(self.W.weight, std=evidence.answers.shape[1] ** -.5)
            if projection.shape != self.W.weight.shape or not torch.isfinite(projection).all():
                raise ValueError("Finite aligned projection required")
            with torch.no_grad():
                self.W.weight.copy_(projection)

    def inputs_embeds(self, batch):
        embeddings = self.backbone.get_input_embeddings()(batch["input_ids"])
        prefix = []
        if self.llm_slot != "none":
            prefix.append(self.table(batch["model_indices"]).to(embeddings.dtype).unsqueeze(1))
        if self.k:
            vectors, valid = self.evidence.batch(batch["matching_query_indices"], batch["model_indices"], embeddings.device)
            start = int(self.llm_slot != "none")
            batch["attention_mask"][:, start:self.prefix_tokens] = valid
            prefix.append(self.W(vectors).to(embeddings.dtype))
        return torch.cat([*prefix, embeddings], dim=1)


def encode_queries(tokenizer, texts, max_query_tokens):
    result = {}
    for text in dict.fromkeys(texts):
        ids = query_tokens(tokenizer, text, max_query_tokens)
        result[text] = torch.tensor(ids, dtype=torch.long)
    return result


def pair_batch(model, tokenizer, rows, query_cache, query_indices):
    sequences = [query_cache[text] for text in rows["query"]]
    lengths = torch.tensor(list(map(len, sequences)), dtype=torch.long)
    inputs = torch.full((len(rows), int(lengths.max())), tokenizer.eos_token_id, dtype=torch.long)
    mask = torch.zeros(len(rows), inputs.shape[1] + model.prefix_tokens, dtype=torch.long)
    for i, ids in enumerate(sequences):
        inputs[i, :len(ids)] = ids
        mask[i, :len(ids) + model.prefix_tokens] = 1
    batch = {"input_ids": inputs, "attention_mask": mask,
             "query_indices": lengths + model.prefix_tokens - 1,
             "model_indices": torch.tensor([model.id_to_index[m] for m in rows.model]),
             "matching_query_indices": torch.tensor([query_indices[q] for q in rows.query_id])}
    device = next(model.parameters()).device
    return {name: value.to(device) for name, value in batch.items()}


@torch.no_grad()
def score_frame(model, tokenizer, frame, batch_size, query_cache, query_indices):
    if "label" in frame or frame.empty:
        raise ValueError("Scoring requires nonempty label-free pairs")
    model.eval()
    scores = [model(pair_batch(model, tokenizer, frame.iloc[start:start + batch_size], query_cache,
                               query_indices)).detach().float().cpu()
              for start in range(0, len(frame), batch_size)]
    result = frame[["query_id", "model"]].copy().reset_index(drop=True)
    result["score"] = torch.cat(scores).numpy()
    if not np.isfinite(result.score).all():
        raise ValueError("Nonfinite predictions")
    return result


def cached_list_backward(model, forward_chunk, labels, micro_batch_size, loss_settings):
    if labels.ndim != 1 or not len(labels) or micro_batch_size < 1:
        raise ValueError("One complete nonempty list and positive micro-batches required")
    device = next(model.parameters()).device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    states, values = [], []
    with torch.no_grad():
        for start in range(0, len(labels), micro_batch_size):
            states.append((torch.get_rng_state(), torch.cuda.get_rng_state(device) if devices else None))
            values.append(forward_chunk(start, start + micro_batch_size))
    scores = torch.cat(values).reshape(1, -1).requires_grad_()
    loss = neural_ndcg(scores, labels.to(device).reshape(1, -1), **loss_settings)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite listwise loss")
    gradients, = torch.autograd.grad(loss, scores)
    for start, (cpu_state, cuda_state) in zip(range(0, len(labels), micro_batch_size), states):
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
            output = forward_chunk(start, start + micro_batch_size)
            output.backward(gradients[0, start:start + len(output)])
    return float(loss.detach())


def trainable_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def restore_trainable(model, state):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name])


def update_best(state, model, epoch, score):
    if state["best_score"] is None or score > state["best_score"]:
        state.update(best_score=score, best_epoch=epoch, best_weights=trainable_state(model), bad_epochs=0)
    else:
        state["bad_epochs"] += 1


def make_optimizer(model, settings, steps_per_epoch, max_epochs):
    special, groups = set(), []
    if model.llm_slot == "token" and model.table.weight.requires_grad:
        groups.append({"name": "tokens", "params": [model.table.weight],
                       "lr": settings["token_lr"], "weight_decay": settings["token_weight_decay"]})
    elif model.llm_slot == "answer-rate":
        groups.append({"name": "answer_rate_affine", "params": [model.table.w, model.table.b],
                       "lr": settings["affine_lr"], "weight_decay": settings["affine_weight_decay"]})
    if model.k:
        groups.append({"name": "W", "params": [model.W.weight],
                       "lr": settings["projection_lr"], "weight_decay": settings["projection_weight_decay"]})
    special.update(id(p) for group in groups for p in group["params"])
    ordinary = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in special]
    groups.insert(0, {"name": "lora_head", "params": [p for _, p in ordinary],
                      "lr": settings["learning_rate"], "weight_decay": settings["weight_decay"]})
    optimizer = torch.optim.AdamW(groups, betas=tuple(settings["betas"]), eps=settings["eps"])
    warmup, total = int(settings["warmup_epochs"] * steps_per_epoch), max_epochs * steps_per_epoch

    return optimizer, warmup_linear(optimizer, warmup, total)


def epoch_batches(size, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(size)


def validate(model, tokenizer, frame, settings, ties, query_cache, query_indices):
    predictions = score_frame(model, tokenizer, frame.drop(columns="label"), settings["eval_pairs_per_batch"],
                              query_cache, query_indices)
    models = sorted(frame.model.unique())
    labels = frame.pivot(index="query_id", columns="model", values="label").reindex(columns=models)
    scores = predictions.pivot(index="query_id", columns="model", values="score").reindex(
        index=labels.index, columns=models)
    values = ndcg_rows(labels.to_numpy(), scores.to_numpy(), [ties[m] for m in models],
                       settings["validation_k"], exclude_zero=True)
    if not np.isfinite(values).any():
        raise ValueError("No evaluable validation queries")
    return float(np.nanmean(values))


def fit(model, tokenizer, train, val, settings, directory, cfg, *, seed, ties,
        query_cache, query_indices, resume=False, after_epoch=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if train.empty or val.empty:
        raise ValueError("Training and validation must be nonempty")
    lists = [rows.reset_index(drop=True) for _, rows in train.groupby("query_id", sort=True)]
    optimizer, scheduler = make_optimizer(model, settings, len(lists), settings["max_epochs"])
    names = {id(p): n for n, p in model.named_parameters()}
    state = {"epoch": 0, "best_score": None, "best_epoch": None, "best_weights": None,
             "bad_epochs": 0, "history": [], "optimizer_groups": [
                 {"name": g["name"], "lr": g["initial_lr"], "weight_decay": g["weight_decay"],
                  "parameters": [names[id(p)] for p in g["params"]]} for g in optimizer.param_groups]}
    cfg = {**cfg, "stage2": cfg.get("stage2", settings), "runtime": {**cfg.get("runtime", {}), "seed": seed}}
    if resume:
        check_resume_config(cfg, directory, ("data", "embed", "model", "evidence", "stage1", "stage2"))
    save_config(cfg, directory)
    path, device = directory / "checkpoint.pt", next(model.parameters()).device
    if resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restore_trainable(model, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        restore_rng(saved["rng"], device)
    for epoch in range(state["epoch"], settings["max_epochs"]):
        if state["bad_epochs"] >= settings["patience"]:
            break
        model.train()
        start = time.monotonic()
        losses = []
        for index in epoch_batches(len(lists), seed, epoch):
            rows = lists[index]
            optimizer.zero_grad(set_to_none=True)

            def forward_chunk(start, end):
                return model(pair_batch(model, tokenizer, rows.iloc[start:end], query_cache, query_indices))

            loss = cached_list_backward(model, forward_chunk, torch.tensor(rows.label.to_numpy()),
                                        settings["micro_batch_size"], settings["loss"])
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                    settings["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if rows.label.max() > 0:
                losses.append(loss)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        training_seconds = time.monotonic() - start
        start = time.monotonic()
        score = validate(model, tokenizer, val, settings, ties, query_cache, query_indices)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        validation_seconds = time.monotonic() - start
        state["epoch"] = epoch + 1
        update_best(state, model, epoch + 1, score)
        state["history"].append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)) if losses else 0.,
                                  f"val_ndcg@{settings['validation_k']}": score, "val_loss": 1 - score,
                                  "training_seconds": training_seconds, "validation_seconds": validation_seconds,
                                  "lr": scheduler.get_last_lr()[0]})
        atomic_save({"weights": trainable_state(model), "state": state,
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "rng": capture_rng(device)}, path)
        pd.DataFrame(state["history"]).to_csv(directory / "history.csv", index=False)
        if after_epoch:
            after_epoch(state)
    restore_trainable(model, state["best_weights"])
    return state
