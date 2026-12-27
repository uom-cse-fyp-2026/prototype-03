# Matched stock and forced-path quality diagnostic

| Execution | PPL | Total NLL |
|---|---:|---:|
| stock-raw | 25.531188 | 414.707298 |
| forced-w4-a8 | 25.531188 | 414.707298 |
| forced-w4-a8-stock-optimized | 24.692341 | 410.431117 |
| stock-repacked | 24.692341 | 410.431117 |

| Comparison | Relative PPL change | Argmax agreement |
|---|---:|---:|
| stock-raw_vs_stock-repacked | +3.3972% | 90.62% |
| forced-w4-a8_vs_stock-raw | +0.0000% | 100.00% |
| forced-w4-a8_vs_stock-repacked | +3.3972% | 90.62% |
| forced-w4-a8-stock-optimized_vs_stock-repacked | +0.0000% | 100.00% |
| forced-w4-a8-stock-optimized_vs_forced-w4-a8 | -3.2856% | 90.62% |

Focused window: wikitext-2. See quality-parity.json for per-token NLL/logits and runs/*-focus-projections.json for local FP32-reference projection errors.

Teacher-forced NLL and target/max-logit diagnostics; not full-vocabulary logit parity. Per-projection traces compare forced outputs against local FP32 reference, not stock activations. No performance conclusion from instrumented runs.
