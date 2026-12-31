# Phased implementation plan

## Phase 0: environment and compatibility audit

Inspect device support, installed dependencies, locally available checkpoint files, and MemFlow APIs. Record the outcome in the README. Confirm each model/backend pair before running a measured experiment.

## Phase 1: framework foundation (this increment)

Create package structure, YAML configs, a backend contract, Hugging Face and optional MemFlow adapters, and a deterministic cached-versus-uncached correctness benchmark. Include accelerator synchronization, warmups, repeat measurements, separate memory fields, raw JSON/CSV export, CLI, and tests. Validate the pipeline with a synthetic tiny model; label it as nonresearch data. **Implemented.**

## Phase 2: measurement core and model validation

Pin checkpoint revisions and tokenizer versions for GPT-2 and Qwen2.5-0.5B. Check exact model load, context limit, dtype, device, backend behavior, and numerical tolerance. Add isolated-run measurement, process and accelerator peak memory, and explicit unsupported records. Validate MemFlow against GPT-2 only before benchmark comparison. Bootstrap confidence intervals and explicit failed records are already in the foundation.

## Phase 3: scaling and KV ablation

Run context lengths 128/256/512/1024 and batch sizes 1/2/4/8/16 where supported. Use deterministic prompts and decoding. Measure prefill, per-token decode, TTFT, aggregate throughput, per-request latency, and memory. Compare cached and uncached generation under matched inputs and seeds. Handle GPT-2's 1024-token position limit when prompt plus output exceeds it.

## Phase 4: prefix reuse and cache pressure

Build controlled token-prefix workloads for 0/25/50/75/100% overlap. Report complete-block reusable tokens separately from nominal overlap, reused blocks, cache hit rate, cold/warm TTFT, and throughput. Sweep cache capacities; record eviction, latency, hit rate, utilization, and reference-count/cleanup invariants when exposed by the backend. Mark unsupported metrics explicitly.

## Phase 5: analysis and paper

Aggregate at least 10 measured repetitions per configuration. Report mean, median, sample standard deviation, p95, and bootstrap 95% confidence intervals. Produce publication-quality figures and a report with abstract, introduction, related work, methodology, results, discussion, limitations, and conclusion. Populate results only from actual measurements and identify machine, OS, package versions, revision, dtype, and measurement scope.
