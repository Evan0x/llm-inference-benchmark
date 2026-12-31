"""Optional GPT-2 adapter. MemFlow is never required for the reference path."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from .base import Backend, resolve_device


def compatibility(model_id: str, device: str) -> tuple[bool, str]:
    if importlib.util.find_spec("memflow") is None:
        return False, "MemFlow is not installed"
    if device == "cuda":
        return False, "MemFlow 0.3.0 supports CPU and MPS, not CUDA"
    if model_id == "synthetic-tiny-gpt2":
        return False, "synthetic tiny model is only implemented by the Hugging Face backend"
    if "qwen" in model_id.lower():
        return False, "MemFlow 0.3.0 only implements GPT-2 inference"
    if model_id not in {"gpt2", "openai-community/gpt2"} and "gpt2" not in model_id.lower():
        return False, "MemFlow 0.3.0 only implements GPT-2 inference"
    return True, "GPT-2 adapter available; checkpoint loading still required"


class MemFlowBackend(Backend):
    name = "memflow"

    def __init__(self, model_id: str, *, device: str = "cpu", dtype: str = "float32",
                 revision: str | None = None, local_files_only: bool = False,
                 budget_bytes: int = 256 * 1024 * 1024):
        self.device = resolve_device(device)
        supported, reason = compatibility(model_id, self.device)
        if not supported:
            raise RuntimeError(reason)
        if dtype != "float32":
            raise RuntimeError("initial MemFlow adapter requires float32 for comparable logits")
        if revision is not None:
            raise RuntimeError("MemFlow adapter cannot pin a Hub revision; supply a local checkpoint")
        if local_files_only and not Path(model_id).is_dir():
            from huggingface_hub import try_to_load_from_cache
            for filename in ("config.json", "model.safetensors", "tokenizer.json"):
                cached = try_to_load_from_cache(model_id, filename)
                if not isinstance(cached, str):
                    raise FileNotFoundError(f"MemFlow offline load requires cached {filename} for {model_id}")
        from memflow import EngineConfig, MemFlowEngine
        self.model_id, self.revision, self.dtype = model_id, revision, dtype
        self.engine = MemFlowEngine(EngineConfig(device=self.device, kv_cache=True,
                                                  budget_bytes=budget_bytes))
        # This benchmark supplies token IDs, so the engine does not need a tokenizer.
        self.engine.initialize(model_id, tokenizer=object(), local_files_only=local_files_only)
        self._has_past = False

    def reset_cache(self) -> None:
        if self.engine.adapter.kv_cache is not None:
            self.engine.adapter.kv_cache.clear()
        self._has_past = False

    def next_logits(self, input_ids: torch.Tensor, *, use_cache: bool) -> torch.Tensor:
        ids = input_ids[:, -1:] if use_cache and self._has_past else input_ids
        logits = self.engine.adapter.forward(ids, kv_cache=self.engine.adapter.kv_cache if use_cache else None)
        self._has_past = use_cache
        return logits[:, -1, :].float().cpu()

    def synchronize(self) -> None:
        self.engine.adapter.backend.synchronize()

    def accelerator_allocated_bytes(self) -> int | None:
        return self.engine.adapter.backend.memory().allocated_bytes

    def theoretical_kv_bytes(self, sequence_length: int, batch_size: int = 1) -> int:
        c = self.engine.adapter.config
        return int(2 * c.n_layer * batch_size * c.n_embd * sequence_length * 4)

    def close(self) -> None:
        self.engine.close()
