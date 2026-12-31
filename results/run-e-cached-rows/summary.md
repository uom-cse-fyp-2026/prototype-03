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
| adaptive | 24.5284 | +1.9534 |

## Guard

| Replay | Coverage | False-safe | False-fallback |
| --- | ---: | ---: | ---: |
| clean | 75.1% | 41 | 10125 |
| spike | 31.0% | 192 | 39022 |
| mixed | 86.6% | 125 | 8787 |

## Decode

### idle
- stock — 35.54 tokens/s, 0.00% control time, 0 switches
- a8 — 29.52 tokens/s, 0.00% control time, 0 switches
- fp32 — 22.53 tokens/s, 0.00% control time, 0 switches
- activation — 29.22 tokens/s, 0.55% control time, 12366 switches
- adaptive — 29.50 tokens/s, 0.78% control time, 14262 switches

### contended
- stock — 0.42 tokens/s, 0.00% control time, 0 switches
- a8 — 0.44 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.44 tokens/s, 0.00% control time, 0 switches
- activation — 0.44 tokens/s, 0.02% control time, 12366 switches
- adaptive — 0.44 tokens/s, 0.12% control time, 14307 switches

### transition
- stock — 0.86 tokens/s, 0.00% control time, 0 switches
- a8 — 0.87 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.86 tokens/s, 0.00% control time, 0 switches
- activation — 0.87 tokens/s, 0.03% control time, 12366 switches
- adaptive — 0.87 tokens/s, 0.13% control time, 14282 switches
