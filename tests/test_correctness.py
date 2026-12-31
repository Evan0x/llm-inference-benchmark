import torch
import pytest
import json
from transformers import GPT2Config, GPT2LMHeadModel

from backends.huggingface import HuggingFaceBackend
from backends.memflow import MemFlowBackend, compatibility
from benchmarks.correctness import run_correctness
from benchmarks.cli import main
from analysis.stats import describe


def test_synthetic_cached_uncached_match():
    torch.manual_seed(42)
    backend = HuggingFaceBackend("synthetic-tiny-gpt2")
    try:
        records = run_correctness(backend, torch.tensor([[0, 4, 8, 12]]),
                                  new_tokens=3, warmups=1, repetitions=2)
        assert len(records) == 4
        assert all(row.generated_token_equality for row in records)
        assert max(row.maximum_absolute_logit_error for row in records) < 1e-4
        assert all(row.prefill_seconds > 0 and row.total_seconds >= row.prefill_seconds for row in records)
        assert all(row.theoretical_kv_bytes > 0 for row in records)
        assert backend._past is None
    finally:
        backend.close()


def test_memflow_rejects_qwen():
    supported, reason = compatibility("Qwen/Qwen2.5-0.5B", "cpu")
    assert not supported
    assert "GPT-2" in reason


def test_repeat_statistics_are_deterministic():
    first = describe([1.0, 2.0, 3.0, 4.0], seed=7)
    assert first == describe([1.0, 2.0, 3.0, 4.0], seed=7)
    assert first["mean"] == 2.5
    assert first["standard_deviation"] > 1.0
    assert first["bootstrap_mean_95_ci"][0] <= 2.5 <= first["bootstrap_mean_95_ci"][1]


def test_memflow_local_gpt2_integration(tmp_path):
    pytest.importorskip("memflow")
    torch.manual_seed(42)
    checkpoint = tmp_path / "gpt2-checkpoint"
    model = GPT2LMHeadModel(GPT2Config(vocab_size=128, n_positions=64, n_layer=2,
                                       n_head=2, n_embd=32, bos_token_id=0, eos_token_id=1))
    model.save_pretrained(checkpoint, safe_serialization=True)
    backend = MemFlowBackend(str(checkpoint), local_files_only=True)
    try:
        records = run_correctness(backend, torch.tensor([[0, 4, 8, 12]]),
                                  new_tokens=3, warmups=0, repetitions=1)
        assert len(records) == 2
        assert all(record.generated_token_equality for record in records)
        assert max(record.maximum_absolute_logit_error for record in records) < 1e-4
        assert backend.engine.adapter.kv_cache.sequence_length == 0
    finally:
        backend.close()


def test_failed_load_writes_explicit_status(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("model_id: unavailable-gpt2-checkpoint\nlocal_files_only: true\n")
    output = tmp_path / "raw"
    assert main(["correctness", "--config", str(config), "--output", str(output)]) == 1
    files = list(output.glob("*.json"))
    assert len(files) == 1
    report = json.loads(files[0].read_text())
    assert report["status"] == "failed"
    assert report["measurements"] == []
    assert not list(output.glob("*.csv"))
