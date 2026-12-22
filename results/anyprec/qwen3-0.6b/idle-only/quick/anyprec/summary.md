# qwen3-0.6b adaptive FFN experiment

The **anyprec** weight backend provided 29 static configurations.

The quick profile used CPUs 1, 2, 3, 4, 5, 7, 8, 9 with 8 threads. CPU logs record 453 accepted and 66 failed or rejected attempts. The selected affinity mask is shared with other VM users.

Calibration selected **k=1** with **a8_residual**. Lowest clean validation decode time among replay-ranked and native-eligible finalists.. The local relative L2 budget was 10.0%. The safety margin and replay errors are empirical projection measurements.

Eligibility uses paired and trajectory local errors and memory. Model-quality results are presented as trade-offs because an eligibility threshold was left unspecified.

Perplexity, decode throughput, latency and RSS are from the quiet WikiText-2 pass. Inspector and controller shares use the instrumented WikiText-2 pass and its own decode time.

| Condition | Mode | Status | Perplexity | ? BF16 | ? FP32 | Decode tok/s | Mean ms | P95 ms | RSS MiB | Inspector | Controller |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | fp32 | measured | 22.781 | -0.27% | +0.00% | 4.39 | 227.91 | 229.97 | 3201.0 | unavailable | unavailable |
| idle | w7-a8 | measured | 25.025 | +9.56% | +9.85% | 8.94 | 111.90 | 129.08 | 1132.4 | unavailable | unavailable |
| idle | w6-a8 | measured | 26.260 | +14.96% | +15.27% | 9.89 | 101.14 | 113.10 | 1132.5 | unavailable | unavailable |
| idle | wfp32-afp32 | measured | 25.805 | +12.97% | +13.27% | 10.50 | 95.27 | 105.68 | 1470.2 | unavailable | unavailable |
| idle | bf16 | measured | 22.842 | +0.00% | +0.27% | 8.71 | 114.78 | 116.11 | 1767.8 | unavailable | unavailable |
| idle | w6-afp32 | measured | 25.873 | +13.27% | +13.57% | 9.91 | 100.94 | 107.55 | 1132.4 | unavailable | unavailable |
| idle | w5-afp32 | measured | 25.990 | +13.78% | +14.08% | 10.58 | 94.56 | 102.84 | 1132.5 | unavailable | unavailable |
| idle | w5-a4 | measured | 35.312 | +54.59% | +55.00% | 10.50 | 95.22 | 105.66 | 1132.5 | unavailable | unavailable |
| idle | w7-afp32 | measured | 25.507 | +11.67% | +11.97% | 9.12 | 109.60 | 118.52 | 1132.4 | unavailable | unavailable |
| idle | w3-abf16 | measured | 27.127 | +18.76% | +19.08% | 12.16 | 82.23 | 90.18 | 1132.5 | unavailable | unavailable |
| idle | w4-a4 | measured | 39.490 | +72.88% | +73.34% | 11.36 | 88.01 | 97.23 | 1132.4 | unavailable | unavailable |
| idle | wfp32-a4 | measured | 46.759 | +104.70% | +105.25% | 10.48 | 95.41 | 99.83 | 1470.4 | unavailable | unavailable |
| idle | w5-abf16 | measured | 25.762 | +12.79% | +13.09% | 10.50 | 95.21 | 103.16 | 1132.6 | unavailable | unavailable |
| idle | w4-abf16 | measured | 25.162 | +10.16% | +10.45% | 11.52 | 86.83 | 97.48 | 1132.4 | unavailable | unavailable |
| idle | w7-a4 | measured | 41.222 | +80.47% | +80.95% | 9.17 | 109.09 | 117.61 | 1132.4 | unavailable | unavailable |
| idle | multi-scored | measured | 25.881 | +13.30% | +13.60% | 10.78 | 92.73 | 96.47 | 1804.6 | 0.54% | 0.67% |
| idle | w7-abf16 | measured | 26.282 | +15.06% | +15.37% | 9.23 | 108.37 | 116.65 | 1132.4 | unavailable | unavailable |
| idle | w6-a4 | measured | 35.170 | +53.97% | +54.38% | 9.72 | 102.85 | 113.67 | 1132.3 | unavailable | unavailable |
| idle | w4-afp32 | measured | 24.929 | +9.14% | +9.43% | 11.45 | 87.33 | 95.67 | 1132.5 | unavailable | unavailable |
| idle | w6-abf16 | measured | 25.921 | +13.48% | +13.78% | 9.63 | 103.88 | 117.38 | 1132.4 | unavailable | unavailable |
| idle | w8-abf16 | measured | 25.990 | +13.78% | +14.09% | 8.15 | 122.64 | 140.42 | 1132.5 | unavailable | unavailable |
| idle | w8-a8 | measured | 24.407 | +6.85% | +7.14% | 8.22 | 121.72 | 133.91 | 1132.6 | unavailable | unavailable |
| idle | wfp32-abf16 | measured | 25.293 | +10.73% | +11.02% | 10.47 | 95.48 | 104.67 | 1470.6 | unavailable | unavailable |
| idle | w4-a8 | measured | 25.283 | +10.69% | +10.98% | 11.57 | 86.44 | 90.89 | 1132.5 | unavailable | unavailable |
| idle | w3-a8 | measured | 26.710 | +16.94% | +17.25% | 12.32 | 81.16 | 84.44 | 1132.4 | unavailable | unavailable |
| idle | w5-a8 | measured | 26.834 | +17.48% | +17.79% | 10.62 | 94.18 | 100.41 | 1132.3 | unavailable | unavailable |
| idle | stock | measured | 24.692 | +8.10% | +8.39% | 24.83 | 40.28 | 41.56 | 995.7 | unavailable | unavailable |
| idle | w4-a6 | measured | 28.456 | +24.58% | +24.91% | 11.47 | 87.19 | 97.72 | 1132.4 | unavailable | unavailable |
| idle | w3-a4 | measured | 49.148 | +115.17% | +115.74% | 12.05 | 83.01 | 88.98 | 1132.5 | unavailable | unavailable |
| idle | w8-afp32 | measured | 25.545 | +11.84% | +12.13% | 8.23 | 121.54 | 131.92 | 1132.5 | unavailable | unavailable |
| idle | w3-afp32 | measured | 26.274 | +15.03% | +15.33% | 12.31 | 81.22 | 84.81 | 1132.5 | unavailable | unavailable |
| idle | w8-a4 | measured | 48.922 | +114.18% | +114.75% | 8.15 | 122.63 | 136.90 | 1132.4 | unavailable | unavailable |
| idle | wfp32-a8 | measured | 24.872 | +8.89% | +9.18% | 10.65 | 93.89 | 98.16 | 1470.6 | unavailable | unavailable |

## Adaptive versus static

- idle validation selection wfp32-a8. Strongest observed eligible static wfp32-afp32.
  - stock adaptive throughput ratio on prompts 0.404 (paired prompt bootstrap 95% CI 0.393 to 0.411).
  - stock adaptive throughput ratio on WikiText-2 0.434 (paired window bootstrap 95% CI 0.430 to 0.439).
  - wfp32-a8 adaptive throughput ratio on prompts 0.997 (paired prompt bootstrap 95% CI 0.973 to 1.011).
  - wfp32-a8 adaptive throughput ratio on WikiText-2 1.013 (paired window bootstrap 95% CI 1.007 to 1.018).
  - wfp32-afp32 adaptive throughput ratio on prompts 0.982 (paired prompt bootstrap 95% CI 0.961 to 0.994).
  - wfp32-afp32 adaptive throughput ratio on WikiText-2 1.027 (paired window bootstrap 95% CI 1.017 to 1.036).

## Adaptive safety and timing

- idle had 0 of 1344 audited local budget violations and 6.55% fallbacks. The inspector occupied 0.53% of prompt decode time. Observed precisions were wfp32-afp32, wfp32-abf16, w5-a8, w5-afp32, wfp32-a8.
- idle met the 5% controller target at 0.67% of instrumented WikiText-2 decode time.

Native timing excludes reference recomputations and trace formatting from per-token decode latency. End-to-end request time includes teacher-forcing loss and excludes trace formatting. Background monitor CPU time is reported separately. Fixed-precision dynamic baselines use a single precision for all phases.

The FP32 projection reference widens original checkpoint values and runs inside the deployment model. The BF16 WikiText reference runs the original model throughout.
