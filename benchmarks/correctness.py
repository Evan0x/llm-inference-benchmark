"""Paired cached and uncached greedy decoding, including timing and logits checks."""
from __future__ import annotations

import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass

import numpy as np
import psutil
import torch
import transformers

from analysis.stats import describe
from backends.base import Backend


@dataclass
class Measurement:
    repetition: int
    cached: bool
    prefill_seconds: float
    decode_seconds: float
    ttft_seconds: float
    total_seconds: float
    tokens_per_second: float
    process_rss_bytes: int
    accelerator_allocated_bytes: int | None
    theoretical_kv_bytes: int
    maximum_absolute_logit_error: float
    generated_token_equality: bool


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _decode(backend: Backend, prompt: torch.Tensor, new_tokens: int, cached: bool):
    backend.reset_cache()
    ids = prompt.clone()
    logits = []
    steps = []
    for _ in range(new_tokens):
        backend.synchronize()
        started = time.perf_counter()
        next_logits = backend.next_logits(ids, use_cache=cached)
        logits.append(next_logits)
        next_id = next_logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, next_id), dim=1)
        backend.synchronize()
        steps.append(time.perf_counter() - started)
    return ids[:, prompt.shape[1]:].tolist(), logits, steps


def run_correctness(backend: Backend, prompt: torch.Tensor, *, new_tokens: int,
                    warmups: int = 1, repetitions: int = 10, seed: int = 42) -> list[Measurement]:
    if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] < 1:
        raise ValueError("initial correctness benchmark requires one nonempty prompt")
    if new_tokens < 2 or warmups < 0 or repetitions < 1:
        raise ValueError("new_tokens >= 2, warmups >= 0, repetitions >= 1 required")
    seed_everything(seed)
    records = []
    for repetition in range(-warmups, repetitions):
        paths = {}
        for cached in (False, True):
            tokens, logits, steps = _decode(backend, prompt, new_tokens, cached)
            paths[cached] = (tokens, logits, steps, psutil.Process().memory_info().rss,
                             backend.accelerator_allocated_bytes())
        plain, reused = paths[False], paths[True]
        max_error = max(float((a - b).abs().max()) for a, b in zip(plain[1], reused[1]))
        equal = plain[0] == reused[0]
        if repetition >= 0:
            for cached in (False, True):
                _, _, steps, rss, accelerator = paths[cached]
                total = sum(steps)
                decode = sum(steps[1:])
                records.append(Measurement(
                    repetition=repetition, cached=cached,
                    prefill_seconds=steps[0], decode_seconds=decode,
                    ttft_seconds=steps[0], total_seconds=total,
                    tokens_per_second=(new_tokens - 1) / decode if decode else 0.0,
                    process_rss_bytes=rss, accelerator_allocated_bytes=accelerator,
                    theoretical_kv_bytes=backend.theoretical_kv_bytes(prompt.shape[1] + new_tokens - 1),
                    maximum_absolute_logit_error=max_error, generated_token_equality=equal))
    backend.reset_cache()
    return records


def metadata(backend: Backend, seed: int) -> dict:
    processor = platform.processor()
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, check=False)
        processor = result.stdout.strip() or processor
    return {
        "backend": backend.name, "model_id": backend.model_id,
        "model_revision": backend.revision, "dtype": backend.dtype,
        "device": backend.device, "seed": seed, "architecture": platform.machine(),
        "processor": processor, "total_ram_bytes": psutil.virtual_memory().total,
        "operating_system": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__,
    }


def summarize(records: list[Measurement]) -> dict:
    result = {}
    for cached in (False, True):
        group = [r for r in records if r.cached == cached]
        result["cached" if cached else "uncached"] = {
            "timing_and_memory": {
                field: describe([getattr(r, field) for r in group])
                for field in ("prefill_seconds", "decode_seconds", "ttft_seconds",
                              "total_seconds", "tokens_per_second", "process_rss_bytes",
                              "theoretical_kv_bytes")
            },
            "max_absolute_logit_error": max(r.maximum_absolute_logit_error for r in group),
            "all_generated_tokens_equal": all(r.generated_token_equality for r in group),
        }
        accelerators = [r.accelerator_allocated_bytes for r in group]
        result["cached" if cached else "uncached"]["timing_and_memory"]["accelerator_allocated_bytes"] = (
            describe(accelerators) if all(x is not None for x in accelerators) else None)
    return result


def rows(records: list[Measurement]) -> list[dict]:
    return [asdict(record) for record in records]
