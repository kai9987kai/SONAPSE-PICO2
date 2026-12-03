# SONAPSE-PICO2 status

| Sensor flips | Frozen PICO1 | Compact GRU | Compact + gated memory | Paired gain over PICO1 (95% CI) |
|---|---|---|---|---|
| 5% | 28/320 | 47/320 | 144/320 | +36.2 pp [+30.3, +42.2] |
| 0% | 254/320 | 218/320 | 218/320 | -11.2 pp [-16.6, -6.2] |

Primary exact McNemar p = 3.609e-26. Comparison units are held-out layouts for one frozen checkpoint per controller. The effect includes the algorithmic filter and does not establish a training-method advantage.

The earlier locked study used always-on spatial memory with the original frozen GRU.

| Flips | Original | Filtered | Paired change |
|---|---|---|---|
| 5% | 32 | 170 | +43.1% |
| 0% | 244 | 199 | -14.1% |

## Teacher-forced validation accuracy

| Controller | Clean | 5% flips |
|---|---|---|
| PICO1 | 93.64% | 56.55% |
| compact | 91.19% | 60.26% |
| compact-gated | 91.19% | 79.44% |
| clipped64 | 80.66% | 73.83% |
| clipped128 | 79.22% | 73.45% |

2,373 actions on 64 Mapper trajectories, validation seeds 1004000..1004063. These descriptive results use the expert trajectory throughout. The locked table above measures closed-loop completion.

![Validation dashboard](validation-dashboard.png)

## Deployment and verification

| Asset | Bytes |
|---|---|
| models/gru64-kd-qat-noise0.pico2 | 14670 |
| runtime/c/pico2.exe | 22528 |
| runtime/wasm/pico2.wasm | 3928 |
| runtime/wasm/pico2_loader.js | 776 |
| web/index.html | 64223 |
| dist/pico2-windows.zip | 23466 |

24 trajectory/backend comparisons passed. CPU pilots include three occupancy-ablation seeds, two model widths, nine structured corruptions across three environments, six memory arms and six continual-learning arms. See research/LIMITATIONS.md for outstanding work. Next priority is independent training-seed replication of the distilled GRU with clean noninferiority. No external publication performed.
## Additional verification
The final offline page passed Chrome controls for step, model switching, autonomous running and reset. The native CLI and WASM gated pipeline agreed on all 16 steps of a corrupted input fixture. WASM linear memory was 262144 bytes. The NEXUS schema accepted both exported confirmation records. The 18-row conventional architecture screen and the 40-row teacher-forced accuracy sweep are in evidence. The latest scope and unfinished research are recorded in research/LIMITATIONS.md.
