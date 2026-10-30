"""One-query latency with device-resident synthetic response pools."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .benchmark import environment, measure_pipeline, setup
from .config import save_config
from .embed import encode, load_encoder
from .io import write_json
from .prefix import PairEvidence, initial_tokens
from .stage1 import load_backbone
from .stage2 import EvidenceStage2Model, encode_queries, score_frame


def unit_rows(rng, count, dimension):
    values = rng.standard_normal((count, dimension), dtype=np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values


class ResidentPools:
    """Search every candidate; candidate m reuses resident slot m modulo B."""

    def __init__(self, block_size, responses, query_count, dimension, rng, device):
        self.block_size, self.responses_per_llm = block_size, responses
        self.responses = torch.empty((block_size, responses, dimension), dtype=torch.float32, device=device)
        self.sources = torch.empty((block_size, responses), dtype=torch.long, device=device)
        for slot in range(block_size):
            self.responses[slot].copy_(torch.from_numpy(unit_rows(rng, responses, dimension)))
            self.sources[slot].copy_(torch.from_numpy(rng.integers(query_count, size=responses)))
        self.queries = unit_rows(rng, query_count, dimension)

    @torch.no_grad()
    def select(self, vector, evidence, batch_size, device):
        q = torch.as_tensor(vector, device=device)
        n, k, dimension = len(evidence.llm_ids), evidence.k, self.responses.shape[-1]
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            slot = start % self.block_size
            if slot + end - start <= self.block_size:
                block, sources = self.responses[slot:slot + end - start], self.sources[slot:slot + end - start]
            else:
                slots = torch.arange(start, end, device=device) % self.block_size
                block, sources = self.responses[slots], self.sources[slots]
            scores = (block.reshape(-1, dimension) @ q).reshape(end - start, self.responses_per_llm)
            chosen = scores.topk(k, dim=1, sorted=True).indices
            picked = block.gather(1, chosen[..., None].expand(-1, -1, dimension)).cpu().numpy()
            qids = sources.gather(1, chosen).cpu().numpy()
            evidence.answers[start * k:end * k] = picked.reshape(-1, dimension)
            evidence.queries[start * k:end * k] = self.queries[qids.reshape(-1)]


def selected_evidence(n, k, dimension):
    ids = np.arange(n * k, dtype=np.int32).reshape(1, n, k)
    names = [f"candidate_{i}" for i in range(n)]
    return PairEvidence(ids, ids.copy(), np.zeros((n * k, dimension), np.float32),
                        np.zeros((n * k, dimension), np.float32), names)


def efficiency(cfg):
    cfg = setup(cfg)
    settings = cfg["efficiency"]
    grid = settings["n_values"]
    directory = Path(cfg["runtime"]["work_dir"]) / "efficiency"
    directory.mkdir(parents=True, exist_ok=True)
    save_config(cfg, directory)
    device = cfg["runtime"]["device"]
    rng = np.random.default_rng(cfg["runtime"]["seed"])
    encoder = load_encoder(cfg, "bge")
    dimension = cfg["embed"]["hash_dimension"] if cfg["embed"]["backend"] == "hash" else cfg["embed"]["bge"]["dimension"]
    pools = ResidentPools(settings["block_llms"], settings["responses_per_llm"], settings["discovery_queries"],
                          dimension, rng, device)
    backbone, tokenizer = load_backbone(cfg)
    evidence = selected_evidence(1, settings["k"], dimension)
    tokens = initial_tokens(backbone.get_input_embeddings(), tokenizer, evidence.llm_ids,
        seed=cfg["runtime"]["seed"], base_text=cfg["model"]["token_base_text"],
        noise_std=cfg["model"]["token_noise_std"])
    projection = torch.randn(backbone.config.hidden_size, dimension) / dimension**.5
    model = EvidenceStage2Model(backbone, evidence.llm_ids, tokens, projection, cfg["stage2"],
                                evidence=evidence).to(device).eval()
    records = []
    summary = {**environment(device), "settings": {key: value for key, value in settings.items() if key != "smoke"}}
    write_json(directory / "summary.json", summary)
    for n in grid:
        evidence = selected_evidence(n, settings["k"], dimension)
        model.llm_ids, model.evidence = evidence.llm_ids, evidence
        model.id_to_index = {m: i for i, m in enumerate(model.llm_ids)}
        table = initial_tokens(backbone.get_input_embeddings(), tokenizer, model.llm_ids,
            seed=cfg["runtime"]["seed"], base_text=cfg["model"]["token_base_text"],
            noise_std=cfg["model"]["token_noise_std"])
        model.table = nn.Embedding.from_pretrained(table, freeze=True).to(device)
        frame = pd.DataFrame({"query_id": ["query"] * n, "query": [settings["query"]] * n,
                              "model": model.llm_ids})

        def query_encoding(_):
            return encode(encoder, [cfg["embed"]["bge"]["query_prefix"] + settings["query"]], cfg, "bge")[0]

        def selection(vector):
            pools.select(vector, evidence, settings["selection_batch_size"], device)

        def ranking(predictions):
            scores = torch.from_numpy(predictions.score.to_numpy(copy=True)).to(device)
            return scores.argsort(descending=True, stable=True), scores.topk(min(settings["ranking_k"], n))

        def scoring(_):
            cache = encode_queries(tokenizer, frame["query"], cfg["stage1"]["max_query_tokens"])
            return score_frame(model, tokenizer, frame, 2048, cache, {"query": 0})

        with torch.no_grad():
            result = measure_pipeline([("query_encoding", query_encoding), ("evidence_selection", selection),
                ("model_scoring", scoring), ("ranking", ranking)], device, settings["warmups"], settings["repeats"])
        records.extend({"N": n, "batch_size": 2048, "stage": stage,
                        "median_seconds": values["median_seconds"],
                        "runs_seconds": json.dumps(values["runs_seconds"])} for stage, values in result.items())
        pd.DataFrame(records).to_csv(directory / "timings.csv", index=False)
    write_json(directory / "summary.json", summary)
    return summary
