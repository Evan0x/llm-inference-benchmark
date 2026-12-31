# LLM inference benchmark

**Research:** The Hidden Cost of LLM Inference: An Empirical Study of KV Cache Efficiency and Prefix Reuse

This repository is being built in phases. The current increment provides a backend interface and a deterministic cached-versus-uncached correctness benchmark. [The phased plan](paper/PLAN.md) describes the remaining experiments. No research benchmark results are claimed yet.

## Environment audit (2026-12-30)

- Apple M4 MacBook Air, 16 GiB unified memory, macOS 27.3.1, Python 3.13.12.
- PyTorch 2.12.0: MPS available; CUDA unavailable. Transformers 5.12.1 is installed.
- The local Hugging Face cache has a GPT-2 revision reference, but no GPT-2 weight file. No Qwen2.5-0.5B checkpoint was found.
- Adjacent `../memflow` package is importable (version 0.3.0). Its `MemFlowEngine` and `GPT2Adapter` support GPT-2 on CPU/MPS, with optional KV and prefix caches. It does not provide a Qwen adapter or CUDA support. Its GPT-2 adapter requires a safetensors checkpoint.
- A temporary, randomly initialized GPT-2 safetensors checkpoint passed the MemFlow CPU cached-versus-uncached integration check. This validates interface compatibility, not research performance.
- Seaborn is not installed in the inspected environment. It is declared as a project dependency for later plotting work.

## Install and run

```bash
python3 -m pip install -e '.[test]'
python3 -m benchmarks.cli verify --config configs/smoke.yaml
python3 -m benchmarks.cli correctness --config configs/smoke.yaml
python3 -m pytest -q
```

The smoke config uses a seeded, randomly initialized tiny GPT-2 model. It needs no download and is **not research data**. The CLI writes JSON and CSV under `results/raw/`; these files are ignored by Git. For a real GPT-2 or Qwen run, choose the corresponding YAML config and allow checkpoint download. Record the exact downloaded revision before treating output as reproducible research. MemFlow can be selected with `backend: memflow` for GPT-2 only; install its package separately and supply a compatible checkpoint.

`correctness` performs one warmup and ten measured repetitions by default. For each repetition it runs uncached and cached greedy decoding from the same prompt, compares every next-token logit vector, and checks generated token equality. It records prefill time, decode time, TTFT, decode tokens per second, process RSS, current accelerator allocation, and theoretical full-precision KV bytes. Summaries include mean, median, sample standard deviation, p95, and a seeded percentile-bootstrap 95% interval for the mean. Theoretical KV bytes are a formula, not observed memory. Current RSS/accelerator allocation are snapshots, not peaks. Each backend path resets its cache before a request; the benchmark clears it after completion. Failed runs produce JSON with an explicit failure status.

`all` is reserved for the complete suite and currently reports that it is unavailable. The remaining experiment matrix, statistics, and publication figures are planned in [paper/PLAN.md](paper/PLAN.md).
