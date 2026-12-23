# Native framework AOT and weight-residency ablation

| Mode | Decode tok/s | PPL | RSS MiB | Variant MiB | Audited local violations |
|---|---:|---:|---:|---:|---:|
| stock | 25.569 | 24.6923 | 827.5 | 0.0 | n/a |
| interpreted | 17.480 | 24.9566 | 1857.5 | 1115.6 | 3 |
| aot | 17.463 | 24.9609 | 1857.7 | 1115.6 | 3 |
| interpreted-pruned | 17.484 | 24.9405 | 1729.7 | 988.3 | 3 |
| aot-pruned | 17.455 | 24.9700 | 1730.1 | 988.3 | 3 |

Quality reference: stock. Predeclared deployment recommendation: stock.
Paired window intervals are descriptive; repeat across sessions and devices for final claims.
CPU timing: strict
