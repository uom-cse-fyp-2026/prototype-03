# qwen3-0.6b adaptive inference

Timed generations: 540

## Quality

| Mode | PPL | Δ vs BF16 reference |
| --- | ---: | ---: |
| bf16 | 22.5750 | +0.0000 |
| stock | 24.6500 | +2.0750 |
| a8 | 24.5975 | +2.0226 |
| fp32 | 24.6151 | +2.0401 |
| activation | 24.5867 | +2.0118 |
| adaptive | 24.5800 | +2.0051 |

## Guard

| Replay | Coverage | False-safe | False-fallback |
| --- | ---: | ---: | ---: |
| clean | 75.1% | 41 | 10125 |
| spike | 31.0% | 192 | 39022 |
| mixed | 86.6% | 125 | 8787 |

## Decode

### idle
- stock — 33.75 tokens/s, 0.00% control time, 0 switches
- a8 — 33.87 tokens/s, 0.00% control time, 0 switches
- fp32 — 24.96 tokens/s, 0.00% control time, 0 switches
- activation — 31.04 tokens/s, 0.53% control time, 12366 switches
- adaptive — 30.45 tokens/s, 0.72% control time, 12814 switches

### contended
- stock — 0.45 tokens/s, 0.00% control time, 0 switches
- a8 — 0.46 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.46 tokens/s, 0.00% control time, 0 switches
- activation — 0.47 tokens/s, 0.02% control time, 12366 switches
- adaptive — 0.45 tokens/s, 0.12% control time, 13126 switches

### transition
- stock — 0.90 tokens/s, 0.00% control time, 0 switches
- a8 — 0.89 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.92 tokens/s, 0.00% control time, 0 switches
- activation — 0.93 tokens/s, 0.03% control time, 12366 switches
- adaptive — 0.89 tokens/s, 0.13% control time, 13023 switches
