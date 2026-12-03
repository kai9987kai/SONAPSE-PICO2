# CPU runtime measurements

| Noise | Spatial filter (Python) | Native steps | Mismatches vs NumPy | Median µs | P95 µs | P99 µs |
|---|---|---|---|---|---|---|
| 0 | False | 2587 | 0 | 491.8 | 835.6 | 2332.8 |
| 0 | True | 2689 | 0 | 450.7 | 731.7 | 1196.5 |
| 0.05 | False | 3763 | 0 | 459.0 | 1207.3 | 2706.5 |
| 0.05 | True | 3139 | 0 | 464.4 | 1995.5 | 3627.9 |
| 0.15 | False | 3814 | 0 | 480.2 | 1104.4 | 2401.8 |
| 0.15 | True | 3625 | 0 | 431.7 | 947.6 | 2799.5 |

Native timers include the ctypes step call and exclude observation copies and filtering. Runs shared the machine with other experiments. The original evaluator measured 69.1 µs per batch-one step. Peak resident memory remains unmeasured.
