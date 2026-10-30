"""Shared training schedules, random states and runtime setup."""

import random

import numpy as np


def setup_runtime(seed=None, *, device="cpu", threads=None, seed_host=True, preserve_precision=False):
    if seed is not None and seed_host:
        random.seed(seed)
        np.random.seed(seed)
    if device is None:
        return
    import torch

    if seed is not None:
        torch.manual_seed(seed)
        if torch.device(device).type == "cuda":
            torch.cuda.manual_seed_all(seed)
    if threads is not None:
        torch.set_num_threads(threads)
    if not preserve_precision:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def warmup_linear(optimizer, warmup, total):
    import torch

    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0., (total - step) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def capture_rng(device):
    import torch

    numpy_state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}


def restore_rng(state, device):
    import torch

    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def query_tokens(tokenizer, text, max_length):
    ids = tokenizer.encode(text, add_special_tokens=True)
    if not ids or ids[0] != tokenizer.bos_token_id or len(ids) > max_length:
        raise ValueError("Queries require BOS and must fit max_query_tokens without truncation")
    return ids
