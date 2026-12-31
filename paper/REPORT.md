# The Hidden Cost of LLM Inference: An Empirical Study of KV Cache Efficiency and Prefix Reuse

## Abstract

Pending measured experiments.

## Introduction

Transformer inference trades computation for KV storage during autoregressive decoding. This repository will quantify that trade-off under controlled workloads.

## Related work

Pending source review in the final research phase.

## Methodology

The initial correctness benchmark compares greedy cached and uncached decoding on identical token IDs. It synchronizes accelerator operations around each forward pass and includes token selection in TTFT. Ten measured repetitions follow a warmup. Repeat-level summaries report mean, median, sample standard deviation, p95, and a fixed-seed percentile-bootstrap 95% interval for the mean. Synthetic-model smoke results validate the pipeline only and are excluded from research findings.

## Results

No research results have been collected.

## Discussion

Pending measured experiments.

## Limitations

MemFlow 0.3.0 currently exposes a GPT-2-only inference adapter. The initial benchmark measures current process RSS and current accelerator allocation after each path, not peak accelerator allocation.

## Conclusion

Pending measured experiments.
