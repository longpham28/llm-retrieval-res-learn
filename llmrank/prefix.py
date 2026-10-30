"""Reusable evidence prefixes and a frozen response-likelihood model."""

import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def initial_tokens(embedding, tokenizer, llm_ids, *, seed, base_text, noise_std):
    if not llm_ids or len(set(llm_ids)) != len(llm_ids) or noise_std < 0:
        raise ValueError("Unique nonempty LLM IDs and nonnegative noise required")
    ids = tokenizer.encode(base_text, add_special_tokens=False)
    if not ids:
        raise ValueError("Empty token initialization text")
    base = embedding.weight[ids].detach().float().mean(0).cpu()
    rows = []
    for name in llm_ids:
        generator = torch.Generator(device="cpu").manual_seed(
            seed + int.from_bytes(hashlib.new("SHA256", name.encode()).digest()[:4], "big"))
        rows.append(base + torch.randn(base.shape, generator=generator) * noise_std)
    return torch.stack(rows)


class PairEvidence:
    """Flat sample or query-by-model lookup over CPU vector arrays."""

    def __init__(self, text_ids, source_query_ids, answers, queries, llm_ids):
        text_ids, source_query_ids = np.asarray(text_ids), np.asarray(source_query_ids)
        if (text_ids.ndim not in (2, 3) or text_ids.dtype != np.int32
                or source_query_ids.dtype != np.int32 or source_query_ids.shape != text_ids.shape
                or (text_ids < -1).any() or (text_ids >= len(answers)).any()
                or (source_query_ids < -1).any() or (source_query_ids >= len(queries)).any()
                or not np.array_equal(text_ids >= 0, source_query_ids >= 0)
                or ((text_ids[..., 1:] >= 0) & (text_ids[..., :-1] < 0)).any()
                or answers.ndim != 2 or queries.ndim != 2 or answers.shape[1] != queries.shape[1]
                or answers.dtype != np.float32 or queries.dtype != np.float32):
            raise ValueError("Invalid paired evidence IDs, vectors or trailing padding")
        if len(set(llm_ids)) != len(llm_ids) or (text_ids.ndim == 3 and text_ids.shape[1] != len(llm_ids)):
            raise ValueError("Invalid evidence LLM order")
        self.text_ids, self.source_query_ids = text_ids, source_query_ids
        self.answers, self.queries, self.llm_ids = answers, queries, list(llm_ids)
        self.k = text_ids.shape[-1]

    def fixed_sample(self, size):
        def sample(ids):
            ids = np.unique(ids)
            ids = ids[ids >= 0]
            return ids[np.linspace(0, len(ids) - 1, min(size, len(ids)), dtype=np.int64)]

        texts, queries = sample(self.text_ids), sample(self.source_query_ids)
        if not len(texts):
            raise ValueError("Projection initialization requires kept evidence")
        values = np.concatenate([self.queries[queries], self.answers[texts]])
        return torch.tensor(values, dtype=torch.float32), {
            "sample_text_ids": texts.tolist(), "sample_query_ids": queries.tolist(),
            "sample_limit_per_type": size, "sample_rule": "sorted distinct IDs, evenly spaced"}

    def batch(self, rows, models, device):
        rows, models = rows.detach().cpu().numpy(), models.detach().cpu().numpy()
        index = (rows, models) if self.text_ids.ndim == 3 else rows
        ids, qids = self.text_ids[index], self.source_query_ids[index]
        valid = ids >= 0
        values = np.zeros((*ids.shape, 2, self.answers.shape[1]), np.float32)
        values[..., 0, :][valid] = self.queries[qids[valid]]
        values[..., 1, :][valid] = self.answers[ids[valid]]
        values = values.reshape(len(rows), 2 * self.k, self.answers.shape[1])
        return torch.from_numpy(values).to(device), torch.from_numpy(np.repeat(valid, 2, axis=-1)).to(device)


@torch.no_grad()
def rescale_projection(projection, sample, embedding_rows, chunk_size):
    square_sum = sum(float(chunk.float().square().sum(dtype=torch.float64))
                     for chunk in embedding_rows.detach().split(chunk_size))
    target = math.sqrt(square_sum / embedding_rows.numel())
    sample = sample.to(device=projection.weight.device, dtype=projection.weight.dtype)
    before = float(projection(sample).float().square().mean().sqrt())
    if not math.isfinite(target) or not math.isfinite(before) or min(target, before) <= 0:
        raise ValueError("Projection requires positive finite RMS")
    projection.weight.mul_(target / before)
    return {"target_embedding_rms": target, "projected_rms_before": before,
            "projected_rms_after": float(projection(sample).float().square().mean().sqrt()),
            "scale": target / before, "sample_size": len(sample)}


class EvidencePrefixModel(nn.Module):
    """Prefix assembly shared with ranking; Stage 1 freezes every backbone weight."""

    def __init__(self, backbone, llm_ids, tokenizer, settings, seed, *, evidence=None, llm_slot="token"):
        super().__init__()
        if not backbone.config.tie_word_embeddings:
            raise ValueError("Tied input/output embeddings are required")
        if llm_slot not in ("token", "none") or (llm_slot == "none" and (evidence is None or not evidence.k)):
            raise ValueError("A prefix needs an LLM token or evidence")
        self.backbone = backbone.requires_grad_(False).eval()
        self.backbone.config.use_cache = False
        self.llm_ids, self.evidence = list(llm_ids), evidence
        self.llm_slot, self.settings = llm_slot, settings
        self.k = evidence.k if evidence is not None else 0
        self.prefix_tokens = int(llm_slot == "token") + 2 * self.k
        self.W_init = None
        if settings["gradient_checkpointing"]:
            if backbone.config.attention_dropout or any(isinstance(m, nn.Dropout) and m.p for m in backbone.modules()):
                raise ValueError("Checkpointed backbone must be dropout-free")
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if llm_slot == "token":
            self.table = nn.Embedding.from_pretrained(initial_tokens(
                backbone.get_input_embeddings(), tokenizer, llm_ids, seed=seed,
                base_text=settings["token_base_text"], noise_std=settings["token_noise_std"]), freeze=False)
        if self.k:
            self.W = nn.Linear(evidence.answers.shape[1], backbone.config.hidden_size, bias=False)
            nn.init.normal_(self.W.weight, std=1 / math.sqrt(evidence.answers.shape[1]))
            sample, record = evidence.fixed_sample(settings["projection_sample_size"])
            self.W_init = {**rescale_projection(self.W, sample, backbone.get_input_embeddings().weight,
                                               settings["projection_sample_size"]), **record}
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.train(mode and getattr(self.backbone, "is_gradient_checkpointing", False))
        return self

    def inputs_embeds(self, batch):
        embeddings = self.backbone.get_input_embeddings()(batch["input_ids"])
        prefix = []
        if self.llm_slot == "token":
            prefix.append(self.table(batch["model_indices"]).to(embeddings.dtype).unsqueeze(1))
        if self.k:
            vectors, valid = self.evidence.batch(batch["matching_query_indices"], batch["model_indices"], embeddings.device)
            projected = self.W(vectors).to(embeddings.dtype)
            start = int(self.llm_slot == "token")
            batch["attention_mask"][:, start:self.prefix_tokens] = valid.to(batch["attention_mask"].dtype)
            prefix.append(projected)
        return torch.cat([*prefix, embeddings], dim=1)

    def row_losses(self, batch):
        hidden = self.backbone(inputs_embeds=self.inputs_embeds(batch),
                               attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
        rows, positions = (batch["labels"][:, 1:] != -100).nonzero(as_tuple=True)
        targets = batch["labels"][rows, positions + 1]
        selected = hidden[rows, positions]
        weight = self.backbone.get_input_embeddings().weight

        def head_loss(states, labels):
            return F.cross_entropy(F.linear(states.to(weight.dtype), weight).float(), labels, reduction="none")

        losses = []
        for start in range(0, len(targets), self.settings["head_chunk_size"]):
            end = start + self.settings["head_chunk_size"]
            states, labels = selected[start:end], targets[start:end]
            losses.append(checkpoint(head_loss, states, labels, use_reentrant=False)
                          if torch.is_grad_enabled() else head_loss(states, labels))
        counts = torch.bincount(rows, minlength=len(hidden))
        if not len(losses) or (counts == 0).any():
            raise ValueError("Every pair needs response tokens")
        return hidden.new_zeros(len(hidden), dtype=torch.float32).index_add(0, rows, torch.cat(losses)) / counts

    def forward(self, batch):
        counts = (batch["labels"][:, 1:] != -100).sum(1)
        return (self.row_losses(batch) * counts).sum() / counts.sum()


def configure_stage(model, stage, *, projection=None):
    if stage not in ("joint", "step_a", "step_b"):
        raise ValueError("Unknown training stage")
    if stage == "step_b":
        if model.llm_slot != "token":
            raise ValueError("Step B requires new LLM tokens")
        if model.k:
            if projection is None or projection.shape != model.W.weight.shape:
                raise ValueError("Step B requires the Step A projection")
            with torch.no_grad():
                model.W.weight.copy_(projection)
            model.W.requires_grad_(False)
            model.W_init = {"method": "frozen Step A projection"}
    elif projection is not None:
        raise ValueError("Only Step B imports a projection")
    model.stage = stage


def trainable_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_parameters()
            if value.requires_grad or name == "W.weight"}
