"""Initial CLI. Later phases add the full experiment matrix."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from huggingface_hub import try_to_load_from_cache

from backends.base import resolve_device
from backends.huggingface import HuggingFaceBackend
from backends.memflow import MemFlowBackend, compatibility
from benchmarks.correctness import metadata, rows, run_correctness, seed_everything, summarize


def load_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("configuration must be a YAML mapping")
    return data


def verify(config: dict) -> dict:
    device = resolve_device(config.get("device", "auto"))
    models = config.get("models", [config.get("model_id", "synthetic-tiny-gpt2")])
    result = {}
    for model in models:
        synthetic = model == "synthetic-tiny-gpt2"
        local = Path(model).is_dir()
        if synthetic:
            checkpoint_available = True
        elif local:
            checkpoint_available = any((Path(model) / name).is_file() for name in
                                       ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin"))
        else:
            checkpoint_available = any(isinstance(try_to_load_from_cache(model, name), str)
                                       for name in ("model.safetensors", "model.safetensors.index.json",
                                                    "pytorch_model.bin"))
        memflow_supported, memflow_reason = compatibility(model, device)
        result[model] = {
            "huggingface": {"declared_supported": synthetic or local or model.lower() in {
                "gpt2", "openai-community/gpt2", "qwen/qwen2.5-0.5b"},
                "checkpoint_available_locally": checkpoint_available,
                "load_verified": synthetic,
                "reason": "actual model load is checked when the benchmark starts"},
            "memflow": {"declared_supported": memflow_supported, "reason": memflow_reason,
                        "load_verified": False},
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-benchmark")
    parser.add_argument("command", choices=["verify", "correctness", "all"])
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/raw"))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "verify":
        print(json.dumps(verify(config), indent=2))
        return 0
    if args.command == "all":
        parser.error("complete experiment suite is scheduled for later phases; run correctness now")
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    model_id = config.get("model_id", "synthetic-tiny-gpt2")
    backend_name = config.get("backend", "huggingface")
    backend_class = {"huggingface": HuggingFaceBackend, "memflow": MemFlowBackend}.get(backend_name)
    if backend_class is None:
        parser.error(f"unknown backend: {backend_name}")
    backend = None
    try:
        backend = backend_class(model_id, device=config.get("device", "auto"),
                                dtype=config.get("dtype", "float32"),
                                revision=config.get("revision"),
                                local_files_only=bool(config.get("local_files_only", False)))
        prompt = torch.tensor([config.get("prompt_ids", [0, 17, 23, 42, 5, 9, 11, 3])], dtype=torch.long)
        measurements = run_correctness(
            backend, prompt, new_tokens=int(config.get("new_tokens", 4)),
            warmups=int(config.get("warmups", 1)),
            repetitions=int(config.get("repetitions", 10)), seed=seed)
        tolerance = float(config.get("logit_tolerance", 1e-4))
        correct = all(r.generated_token_equality and r.maximum_absolute_logit_error <= tolerance
                      for r in measurements)
        report = {"status": "completed" if correct else "failed_correctness",
                  "logit_tolerance": tolerance,
                  "experimental": model_id != "synthetic-tiny-gpt2",
                  "metadata": metadata(backend, seed), "config": config,
                  "summary": summarize(measurements), "measurements": rows(measurements)}
    except Exception as exc:
        report = {"status": "failed", "error_type": type(exc).__name__,
                  "error": str(exc), "config": config, "measurements": []}
    finally:
        if backend is not None:
            backend.close()
    args.output.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("correctness_%Y%m%dT%H%M%S_%fZ")
    json_path = args.output / f"{stem}.json"
    csv_path = args.output / f"{stem}.csv"
    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if report["measurements"]:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report["measurements"][0]))
            writer.writeheader()
            writer.writerows(report["measurements"])
    print(json.dumps({"json": str(json_path),
                      "csv": str(csv_path) if report["measurements"] else None,
                      "status": report["status"],
                      "summary": report.get("summary"), "error": report.get("error")}, indent=2))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
