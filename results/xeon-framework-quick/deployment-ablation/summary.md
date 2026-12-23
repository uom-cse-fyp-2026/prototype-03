# Native framework AOT and weight-residency ablation

| Mode | Decode tok/s | PPL | RSS MiB | Variant MiB | Audited local violations |
|---|---:|---:|---:|---:|---:|
| stock | 25.743 | 24.6923 | 827.7 | 0.0 | n/a |
| interpreted | 17.326 | 25.8508 | 1747.1 | 1115.6 | 0 |
| aot | 17.330 | 25.3855 | 1747.3 | 1115.6 | 0 |
| interpreted-pruned | 16.906 | 25.3711 | 1619.5 | 988.3 | 0 |
| aot-pruned | 17.403 | 25.3696 | 1619.7 | 988.3 | 0 |

Paired window intervals are descriptive; repeat across sessions and devices for final claims.
CPU timing: strict
