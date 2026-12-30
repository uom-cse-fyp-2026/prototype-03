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
| adaptive | 24.5885 | +2.0135 |

## Guard

| Replay | Coverage | False-safe | False-fallback |
| --- | ---: | ---: | ---: |
| clean | 75.1% | 41 | 10125 |
| spike | 31.0% | 192 | 39022 |
| mixed | 86.6% | 125 | 8787 |

## Decode

### idle
- stock — 35.22 tokens/s, 0.00% control time, 0 switches
- a8 — 33.37 tokens/s, 0.00% control time, 0 switches
- fp32 — 24.00 tokens/s, 0.00% control time, 0 switches
- activation — 29.83 tokens/s, 0.58% control time, 12366 switches
- adaptive — 29.60 tokens/s, 0.76% control time, 12843 switches

### contended
- stock — 0.40 tokens/s, 0.00% control time, 0 switches
- a8 — 0.41 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.40 tokens/s, 0.00% control time, 0 switches
- activation — 0.40 tokens/s, 0.02% control time, 12366 switches
- adaptive — 0.40 tokens/s, 0.12% control time, 12751 switches

### transition
- stock — 0.77 tokens/s, 0.00% control time, 0 switches
- a8 — 0.82 tokens/s, 0.00% control time, 0 switches
- fp32 — 0.80 tokens/s, 0.00% control time, 0 switches
- activation — 0.81 tokens/s, 0.03% control time, 12366 switches
- adaptive — 0.80 tokens/s, 0.13% control time, 13469 switches
