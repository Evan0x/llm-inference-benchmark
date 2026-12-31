"""Small contract for deterministic cache correctness experiments."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Backend(ABC):
    name: str
    device: str
    model_id: str
    revision: str | None
    dtype: str

    @abstractmethod
    def reset_cache(self) -> None:
        """Start an independent request with an empty KV cache."""

    @abstractmethod
    def next_logits(self, input_ids: torch.Tensor, *, use_cache: bool) -> torch.Tensor:
        """Return logits for the next token from the complete input sequence."""

    @abstractmethod
    def synchronize(self) -> None:
        """Wait for outstanding accelerator work before timing stops."""

    @abstractmethod
    def accelerator_allocated_bytes(self) -> int | None:
        """Return current allocated accelerator bytes, if available."""

    @abstractmethod
    def theoretical_kv_bytes(self, sequence_length: int, batch_size: int = 1) -> int:
        """Full precision logical KV size at a given sequence length."""

    def close(self) -> None:
        pass


def resolve_device(requested: str) -> str:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if requested not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"unknown device: {requested}")
    return requested


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def accelerator_allocated_bytes(device: str) -> int | None:
    if device == "mps":
        return int(torch.mps.current_allocated_memory())
    if device == "cuda":
        return int(torch.cuda.memory_allocated())
    return None
