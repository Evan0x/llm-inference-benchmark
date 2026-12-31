"""Reference implementation using Hugging Face Transformers."""
from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

from .base import Backend, accelerator_allocated_bytes, resolve_device, synchronize


class HuggingFaceBackend(Backend):
    name = "huggingface"

    def __init__(self, model_id: str, *, device: str = "cpu", dtype: str = "float32",
                 revision: str | None = None, local_files_only: bool = False):
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.dtype = dtype
        self._torch_dtype = getattr(torch, dtype)
        if model_id == "synthetic-tiny-gpt2":
            config = GPT2Config(vocab_size=128, n_positions=64, n_layer=2, n_head=2,
                                n_embd=32, bos_token_id=0, eos_token_id=1)
            self.model = GPT2LMHeadModel(config)
            self.revision = "random-initialization"
        else:
            config = AutoConfig.from_pretrained(model_id, revision=revision,
                                                local_files_only=local_files_only)
            if not getattr(config, "is_decoder", False) and not getattr(config, "is_encoder_decoder", False):
                # Some causal LM configs omit is_decoder despite supporting generation.
                if config.model_type not in {"gpt2", "qwen2"}:
                    raise ValueError(f"unsupported causal LM architecture: {config.model_type}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, torch_dtype=self._torch_dtype,
                local_files_only=local_files_only)
            self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.model.to(self.device, dtype=self._torch_dtype).eval()
        self._past = None

    def reset_cache(self) -> None:
        self._past = None

    @torch.inference_mode()
    def next_logits(self, input_ids: torch.Tensor, *, use_cache: bool) -> torch.Tensor:
        ids = input_ids.to(self.device)
        if use_cache:
            if self._past is not None:
                ids = ids[:, -1:]
            output = self.model(input_ids=ids, past_key_values=self._past, use_cache=True)
            self._past = output.past_key_values
        else:
            output = self.model(input_ids=ids, use_cache=False)
        return output.logits[:, -1, :].float().cpu()

    def synchronize(self) -> None:
        synchronize(self.device)

    def accelerator_allocated_bytes(self) -> int | None:
        return accelerator_allocated_bytes(self.device)

    def theoretical_kv_bytes(self, sequence_length: int, batch_size: int = 1) -> int:
        config = self.model.config
        layers = getattr(config, "num_hidden_layers", getattr(config, "n_layer", None))
        kv_heads = getattr(config, "num_key_value_heads", None) or getattr(config, "num_attention_heads", getattr(config, "n_head", None))
        heads = getattr(config, "num_attention_heads", getattr(config, "n_head", None))
        hidden = getattr(config, "hidden_size", getattr(config, "n_embd", None))
        head_dim = getattr(config, "head_dim", None) or hidden // heads
        return int(2 * layers * batch_size * kv_heads * sequence_length * head_dim * torch.tensor([], dtype=self._torch_dtype).element_size())
