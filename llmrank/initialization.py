"""Isolated CPU initialization of label-trained tokens and RMS-matched W."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
from torch import nn

from .prefix import initial_tokens, rescale_projection


def canonical_initial_state(embedding, tokenizer, llm_ids, evidence, settings, seed, environment, scratch_dir):
    if embedding.weight.device.type != "cpu":
        raise ValueError("Canonical initialization requires CPU embeddings")
    sample, record = evidence.fixed_sample(settings["projection_sample_size"])
    payload = {"embedding": embedding.weight.detach().cpu(), "sample": sample,
               "sample_record": record, "dimension": evidence.answers.shape[1],
               "base_ids": tokenizer.encode(settings["token_base_text"], add_special_tokens=False),
               "models": list(llm_ids), "settings": settings, "seed": seed}
    env = {**os.environ, **environment, "PYTHONDONTWRITEBYTECODE": "1"}
    package_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = package_root + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory(prefix="ranking-init-", dir=scratch_dir) as scratch:
        source, target = Path(scratch) / "input.pt", Path(scratch) / "output.pt"
        torch.save(payload, source)
        result = subprocess.run([sys.executable, "-B", "-m", "llmrank.initialization", str(source), str(target)],
                                env=env, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Canonical CPU initialization failed: {result.stderr}")
        return torch.load(target, map_location="cpu", weights_only=True)


def worker(source, target):
    payload = torch.load(source, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    settings, seed = payload["settings"], payload["seed"]
    embedding = SimpleNamespace(weight=payload["embedding"])
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: payload["base_ids"])
    with torch.random.fork_rng(devices=[]):
        tokens = initial_tokens(embedding, tokenizer, payload["models"], seed=seed,
                                base_text=settings["token_base_text"], noise_std=settings["token_noise_std"])
        projection = nn.Linear(payload["dimension"], embedding.weight.shape[1], bias=False)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.normal_(projection.weight, std=payload["dimension"] ** -.5, generator=generator)
        info = rescale_projection(projection, payload["sample"], embedding.weight, settings["projection_sample_size"])
    torch.save({"tokens": tokens, "W": projection.weight.detach(),
                "info": {**info, **payload["sample_record"], "seed": seed}}, target)


if __name__ == "__main__":
    worker(*sys.argv[1:])
