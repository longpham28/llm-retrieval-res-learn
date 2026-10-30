"""One-query latency with device-resident response pools."""

import json
from pathlib import Path
import statistics
import time
import tomllib

import numpy as np
import pandas as pd
import torch
from torch import nn

from .benchmark import environment, measure_pipeline, setup, synchronize, timed
from .config import save_config
from .embed import encode, load_encoder
from .evidence import load_sources
from .io import read_json, write_json
from .prefix import PairEvidence, initial_tokens
from .ranking import load_stage1
from .recipes import recipe_name
from .stage1 import load_backbone
from .stage2 import EvidenceStage2Model, encode_queries, restore_trainable, score_frame
from .training import setup_runtime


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


class RaggedPools:
    """Sorted distinct texts per LLM, with query-ID-ordered CSR occurrences."""

    def __init__(self, vectors, text_ids, offsets, occurrence_ptr, occurrences, query_vectors, k=5):
        self.vectors, self.queries, self.k = vectors, query_vectors, k
        device = vectors.device
        self.text_ids = torch.as_tensor(text_ids, dtype=torch.int32, device=device)
        self.offsets_cpu = np.asarray(offsets, dtype=np.int64)
        self.offsets = torch.tensor(self.offsets_cpu, device=device)
        self.occurrence_ptr = torch.as_tensor(occurrence_ptr, dtype=torch.long, device=device)
        self.occurrences = torch.as_tensor(occurrences, dtype=torch.long, device=device)
        self.n = len(offsets) - 1
        width = max(k, int(np.diff(self.offsets_cpu).max(initial=0)))
        rows = np.full((self.n, width), -1, np.int64)
        for model, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            rows[model, :hi - lo] = np.arange(lo, hi)
        self.rows = torch.as_tensor(rows, device=device)
        self.positions = torch.arange(width, device=device)

    def resident_bytes(self):
        return sum(value.numel() * value.element_size() for value in (
            self.vectors, self.queries, self.text_ids, self.offsets, self.occurrence_ptr,
            self.occurrences, self.rows, self.positions))

    def choose_sources(self, rows, similarities):
        flat = rows.flatten()
        if not len(self.occurrences):
            return torch.full_like(rows, -1)
        starts = self.occurrence_ptr[flat.clamp_min(0)]
        lengths = self.occurrence_ptr[flat.clamp_min(0) + 1] - starts
        lengths = lengths.masked_fill(flat < 0, 0)
        segments = torch.repeat_interleave(torch.arange(len(flat), device=flat.device), lengths)
        local = torch.arange(len(segments), device=flat.device) - torch.repeat_interleave(
            lengths.cumsum(0) - lengths, lengths)
        positions = starts[segments] + local
        scores = similarities[self.occurrences[positions]]
        maxima = similarities.new_full((len(flat),), -torch.inf)
        maxima.scatter_reduce_(0, segments, scores, reduce="amax", include_self=True)
        sentinel = len(self.occurrences)
        winners = torch.full_like(flat, sentinel)
        winners.scatter_reduce_(0, segments, positions.masked_fill(scores != maxima[segments], sentinel),
                                reduce="amin", include_self=True)
        chosen = self.occurrences[winners.clamp_max(sentinel - 1)]
        return chosen.masked_fill(flat < 0, -1).reshape(rows.shape)

    @torch.no_grad()
    def select(self, query, n):
        if not 1 <= n <= self.n:
            raise ValueError("N outside resident LLM order")
        similarities = self.vectors[:self.offsets_cpu[n]] @ query
        mapping = self.rows[:n]
        padded = (similarities[mapping.clamp_min(0)].masked_fill(mapping < 0, -torch.inf)
                  if len(similarities) else query.new_full(mapping.shape, -torch.inf))
        values, columns = padded.topk(self.k, dim=1)
        boundary = values[:, -1:]
        width = padded.shape[1]
        ties = self.positions.expand(n, -1).masked_fill(padded != boundary, width)
        tie_columns = ties.topk(self.k, dim=1, largest=False, sorted=True).values
        columns = torch.cat([columns.masked_fill(values <= boundary, width), tie_columns], 1).sort(1).values
        values = padded.gather(1, columns.clamp_max(width - 1)).masked_fill(columns == width, -torch.inf)
        order = torch.argsort(values, dim=1, descending=True, stable=True)[:, :self.k]
        columns = columns.gather(1, order)
        rows = mapping.gather(1, columns.clamp_max(width - 1))
        rows = rows.masked_fill(~torch.isfinite(values.gather(1, order)), -1)
        texts = (self.text_ids[rows.clamp_min(0)].long().masked_fill(rows < 0, -1)
                 if len(self.text_ids) else torch.full_like(rows, -1))
        sources = self.choose_sources(rows, self.queries @ query)
        return texts, sources, rows

    def fill(self, evidence, selection, n):
        _, sources, rows = selection
        valid = rows >= 0
        dimension = self.vectors.shape[1]
        answers = (self.vectors[rows.clamp_min(0)].masked_fill(~valid[..., None], 0).cpu().numpy()
                   if len(self.vectors) else np.zeros((*rows.shape, dimension), np.float32))
        queries = self.queries[sources.clamp_min(0)].masked_fill(~valid[..., None], 0).cpu().numpy()
        evidence.answers[:n * self.k] = answers.reshape(-1, dimension)
        evidence.queries[:n * self.k] = queries.reshape(-1, dimension)
        slots = np.arange(n * self.k, dtype=np.int32).reshape(n, self.k)
        slots[~valid.cpu().numpy()] = -1
        evidence.text_ids[0, :n] = slots
        evidence.source_query_ids[0, :n] = slots


def load_real_pools(arrays, keep, query_ids, chunk_size, device):
    query_order = np.array(sorted(range(len(query_ids)), key=lambda j: query_ids[j]))
    texts, occurrences, ptr, offsets = [], [], [0], [0]
    for ids in arrays["answer_ids"]:
        eligible = query_order[keep[ids[query_order]]]
        ordered = eligible[np.argsort(ids[eligible], kind="stable")]
        unique, counts = np.unique(ids[ordered], return_counts=True)
        texts.append(unique)
        occurrences.append(ordered)
        ptr.extend((np.cumsum(counts) + ptr[-1]).tolist())
        offsets.append(offsets[-1] + len(unique))
    texts = np.concatenate(texts).astype(np.int32)
    vectors = torch.empty((len(texts), arrays["answers"].shape[1]), dtype=torch.float32, device=device)
    order = np.argsort(texts, kind="stable")
    for start in range(0, len(texts), chunk_size):
        rows = order[start:start + chunk_size]
        chunk = torch.from_numpy(arrays["answers"][texts[rows]]).to(device)
        vectors.index_copy_(0, torch.as_tensor(rows, device=device), chunk)
    discovery = arrays["discovery_queries"]
    queries = torch.empty(discovery.shape, dtype=torch.float32, device=device)
    for start in range(0, len(discovery), chunk_size):
        queries[start:start + chunk_size].copy_(torch.from_numpy(np.array(discovery[start:start + chunk_size])))
    return RaggedPools(vectors, texts, offsets, ptr, np.concatenate(occurrences), queries)


def load_trained(cfg, directory, models, splits, evidence):
    saved = tomllib.loads((directory / "effective_config.toml").read_text())
    saved["runtime"].update(work_dir=cfg["runtime"]["work_dir"], device=cfg["runtime"]["device"])
    setup_runtime(saved["runtime"]["seed"], device=saved["runtime"]["device"], preserve_precision=True)
    tokens, projection = load_stage1(saved, "all-llm", 5, "token", models, splits)
    backbone, tokenizer = load_backbone(saved)
    model = EvidenceStage2Model(backbone, models, tokens, projection, saved["stage2"], evidence=evidence)
    restore_trainable(model, torch.load(directory / "best_trainable.pt", map_location="cpu", weights_only=True))
    return model.to(saved["runtime"]["device"]).eval(), tokenizer, saved


def evidence_agreement(pools, vectors, cached):
    equal, differing = 0, 0
    for vector, expected in zip(vectors, cached):
        selected = pools.select(torch.as_tensor(np.array(vector), device=pools.vectors.device), pools.n)[0]
        matches = selected.cpu().numpy() == expected[:, :pools.k]
        equal += int(matches.all(axis=1).sum())
        differing += int((~matches).sum())
    total = len(vectors) * pools.n
    return {"status": "report_only", "queries": len(vectors), "llm_pairs": total,
            "equal_pairs": equal, "fraction_equal": equal / total, "differing_slots": differing}


def real_efficiency(cfg):
    settings = cfg["efficiency"]
    fold, warm, count = (settings[key] for key in ("fold", "warmup_queries", "timed_queries"))
    if (type(fold) is not int or not 0 <= fold < cfg["data"]["folds"]
            or type(warm) is not int or warm < 0 or type(count) is not int or count < 1):
        raise ValueError("Real efficiency requires a valid fold, nonnegative warmup_queries and positive timed_queries")
    root = Path(cfg["runtime"]["work_dir"])
    name = recipe_name("all-llm", 5, "token", False)
    run_dir = root / "runs" / "all-llm" / name / f"fold{fold}"
    if (not all((run_dir / file).is_file() for file in ("run.json", "best_trainable.pt", "effective_config.toml"))
            or read_json(run_dir / "run.json")["status"] != "finished"):
        raise ValueError(f"Missing trained run in {run_dir}; run llmrank run --setting all-llm --method evidence --k 5 --folds {fold} first")
    _, queries, models, discovery, splits, arrays, keep = load_sources(cfg)
    grid = settings["n_values"]
    if not grid or any(type(n) is not int or not 1 <= n <= len(models) for n in grid):
        raise ValueError("n_values must contain available positive LLM counts")
    if cfg["runtime"]["smoke"]:
        warm, count = min(warm, 1), min(count, 2)
    if warm + count > len(queries):
        raise ValueError("Warm-up plus timed queries exceed prepared dev query count")
    device = cfg["runtime"]["device"]
    pools = load_real_pools(arrays, keep, discovery.query_id.tolist(), cfg["embed"]["chunk_size"], device)
    evidence = selected_evidence(len(models), 5, pools.vectors.shape[1])
    evidence.llm_ids = models
    model, tokenizer, saved = load_trained(cfg, run_dir, models, splits, evidence)
    encoder = load_encoder(cfg, "bge", preserve_precision=True)
    cached = np.load(root / "evidence" / "dev_pairs.text_ids.npy", mmap_mode="r", allow_pickle=False)
    agreement = evidence_agreement(pools, arrays["queries"], cached)
    directory = root / "efficiency"
    directory.mkdir(parents=True, exist_ok=True)
    save_config(cfg, directory)
    summary = {**environment(device), "mode": "real", "fold": fold,
               "settings": {key: value for key, value in settings.items() if key != "smoke"},
               "warmup_query_ids": queries.query_id.tolist()[:warm],
               "timed_query_ids": queries.query_id.tolist()[warm:warm + count],
               "resident_bytes": pools.resident_bytes(), "agreement": agreement, "measurements": []}
    records = []
    for n in grid:
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        runs = []
        for i, row in enumerate(queries.iloc[:warm + count].itertuples(index=False)):
            synchronize(device)
            start = time.perf_counter()
            durations = {}
            with torch.no_grad():
                vector, durations["query_encoding"] = timed(lambda: torch.as_tensor(encode(
                    encoder, [cfg["embed"]["bge"]["query_prefix"] + row.query], cfg, "bge")[0], device=device), device)

                def selection():
                    pools.fill(evidence, pools.select(vector, n), n)

                _, durations["evidence_selection"] = timed(selection, device)

                def scoring():
                    frame = pd.DataFrame({"query_id": [row.query_id] * n, "query": [row.query] * n,
                                          "model": models[:n]})
                    cache = encode_queries(tokenizer, frame["query"], saved["stage1"]["max_query_tokens"])
                    return score_frame(model, tokenizer, frame, 2048, cache, {row.query_id: 0})

                predictions, durations["model_scoring"] = timed(scoring, device)

                def ranking():
                    scores = torch.from_numpy(predictions.score.to_numpy(copy=True)).to(device)
                    return scores.argsort(descending=True, stable=True), scores.topk(min(10, n))

                _, durations["ranking"] = timed(ranking, device)
            synchronize(device)
            durations["end_to_end"] = time.perf_counter() - start
            if i >= warm:
                runs.append(durations)
        peak = torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None
        summary["measurements"].append({"N": n, "peak_gpu_bytes": peak})
        records.extend({"N": n, "batch_size": 2048, "stage": stage,
                        "median_seconds": statistics.median(run[stage] for run in runs),
                        "runs_seconds": json.dumps([run[stage] for run in runs]), "peak_gpu_bytes": peak}
                       for stage in runs[0])
        pd.DataFrame(records).to_csv(directory / "timings.csv", index=False)
    write_json(directory / "summary.json", summary)
    return summary


def efficiency(cfg):
    cfg = setup(cfg, preserve_precision=True)
    if cfg["efficiency"]["pools"] == "real":
        return real_efficiency(cfg)
    if cfg["efficiency"]["pools"] != "synthetic":
        raise ValueError('efficiency.pools must be "real" or "synthetic"')
    settings = cfg["efficiency"]
    grid = settings["n_values"]
    directory = Path(cfg["runtime"]["work_dir"]) / "efficiency"
    directory.mkdir(parents=True, exist_ok=True)
    save_config(cfg, directory)
    device = cfg["runtime"]["device"]
    rng = np.random.default_rng(cfg["runtime"]["seed"])
    encoder = load_encoder(cfg, "bge", preserve_precision=True)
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
    summary = {**environment(device), "mode": "synthetic",
               "settings": {key: value for key, value in settings.items() if key != "smoke"}}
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
