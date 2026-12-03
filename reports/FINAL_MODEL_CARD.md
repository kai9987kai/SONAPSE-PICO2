# Compact candidate model card

GRU-64, one initialization (7), 1,024 Mapper demonstrations, 36 epochs, 10 epochs with fake INT4 weights. Clean-teacher soft labels at temperature 2, imitation and auxiliary wall reconstruction. Input is 55 observed values; head emits four navigation logits. Training-only decoder omitted. Use gated memory for the integrated candidate.

| Sensor flips | Frozen PICO1 | Compact GRU | Compact + gated memory | Paired gain over PICO1 (95% CI) |
|---|---|---|---|---|
| 5% | 28/320 | 47/320 | 144/320 | +36.2 pp [+30.3, +42.2] |
| 0% | 254/320 | 218/320 | 218/320 | -11.2 pp [-16.6, -6.2] |
