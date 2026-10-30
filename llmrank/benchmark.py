"""Synchronized wall clocks and reproducible benchmark setup."""

from copy import deepcopy
import statistics
import time

import torch

from .training import setup_runtime
from .config import apply_smoke


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(function, device):
    synchronize(device)
    start = time.perf_counter()
    value = function()
    synchronize(device)
    return value, time.perf_counter() - start


def measure_pipeline(stages, device, warmups, repeats):
    """Each stage consumes the previous value; warm-ups run the whole pipeline."""
    runs = []
    for run in range(warmups + repeats):
        synchronize(device)
        start = time.perf_counter()
        value, durations = None, {}
        for name, function in stages:
            value, durations[name] = timed(lambda: function(value), device)
        synchronize(device)
        durations["end_to_end"] = time.perf_counter() - start
        if run >= warmups:
            runs.append(durations)
    return {stage: {"median_seconds": statistics.median(row[stage] for row in runs),
                    "runs_seconds": [row[stage] for row in runs]} for stage in runs[0]}


def setup(cfg, *, preserve_precision=False):
    cfg = deepcopy(cfg)
    setup_runtime(cfg["runtime"]["seed"], device=cfg["runtime"]["device"],
                  threads=cfg["embed"]["cpu_threads"], preserve_precision=preserve_precision)
    if cfg["runtime"]["smoke"]:
        apply_smoke(cfg, benchmark=True)
    return cfg


def environment(device):
    device = torch.device(device)
    return {"device": str(device), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda}
