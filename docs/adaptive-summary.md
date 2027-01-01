# Adaptive vs stock (qwen3-0.6b, W4 weights, A8/FP32 inputs)

| Run F, idle | Stock | Adaptive |
|---|---|---|
| Tokens/s | 35.40 | 29.67 (about 16% slower) |
| PPL (lower is better) | 24.65 | 24.55 |

Peak memory (Run E): stock 962 MiB, adaptive 1059 MiB (about 10% more).

- Connected the repacked Q4 kernel to adaptive mode.
- This slowed the FP32 path. Caching unpacked rows restored speed to about the no-fix level.
- Cause of the remaining speed gap is not yet known.
- The block_wall_us timer does not yet measure dispatch overhead reliably.
- Cycle and cache-miss counters work only in the forced-precision test, not in these full runs.
