# Qwen3-0.6B AnyPrecision quick run

This run used 8 CPU threads on a shared VM with no artificial CPU load. The WikiText-2 evaluation scored **64 tokens** across four windows. Treat perplexity as a preliminary quality check. Lower perplexity is better.

## Selected results

| Mode | Peak RSS (MiB) | Decode (tokens/s) | Mean (ms/token) | P95 (ms/token) | Perplexity | Max joint error |
|---|---:|---:|---:|---:|---:|---:|
| Stock Q4_K_M | 995.66 | 24.83 | 40.28 | 41.56 | 24.692 | — |
| FP32 | 3201.02 | 4.39 | 227.91 | 229.97 | 22.781 | — |
| BF16 | 1767.76 | 8.71 | 114.78 | 116.11 | 22.842 | — |
| W4-A8 | 1132.52 | 11.57 | 86.44 | 90.89 | 25.283 | 17.65% |
| W5-A8 | 1132.33 | 10.62 | 94.18 | 100.41 | 26.834 | 9.27% |
| W8-A8 | 1132.57 | 8.22 | 121.72 | 133.91 | 24.407 | 7.03% |
| Adaptive (`multi-scored`) | 1804.64 | 10.78 | 92.73 | 96.47 | 25.881 | 6.03% |

W and A give the weight and activation precision for the feed-forward gate and up projections. Peak RSS measures the whole process. The adaptive mode kept both the packed weights (333.375 MiB) and FP32 weights (672 MiB) available.

The last column comes from a separate prompt audit. It measures local relative L2 error from weights and activations together along each mode's own trajectory. The adaptive mode exceeded the 10% limit on **0 of 1,344** projections. W4-A8 exceeded it on **273 of 1,344**. A dash means the mode had no local audit. This limit applies to individual projections and says little about overall language quality on its own.

## Files

- [Full comparison](summary.md) and [CSV](summary.csv) cover all 33 modes. CSV times ending in `_us` are microseconds and `max_trajectory_joint_error` is a fraction.
- [Projection errors](projection-errors.csv) reports percentages for weight, activation and joint errors. The trajectory audit follows each mode's path. The paired audit uses a common W4-AFP32 path. [Predictor errors](prediction-summary.json) assess the error predictor separately.
- [Timings](dataset-performance.json), [quality](quality.json), [process memory](dataset-memory.json) and [weight storage](weight-memory.json) contain the underlying metrics.
- [Precision choices and overhead](dataset-adaptation.json) cover the instrumented pass. The table uses the quiet pass for performance, memory and perplexity.
- [Run settings](manifest.json) record the experiment configuration. Trace paths in the original summaries refer to the full run in commit `781c990`.

## Plots

[Decode speed](plots/dataset-decode_tokens_per_s.png) · [Peak memory](plots/dataset-peak_rss_bytes.png) · [Perplexity](plots/dataset-perplexity.png) · [Throughput and error](plots/throughput-error.png)
