# Exploratory ablations

| Validation GRU | Clean completion | 5% completion |
|---|---|---|
| gru64-kd-qat-noise0 | 73.4% | 14.1% |
| gru64-kd-qat-noise1 | 26.6% | 15.6% |

Occupancy auxiliary at 0% flips: three paired training-seed differences [0.078125, 0.0, -0.0625]. Mean +0.5%. This reconstructs clean local occupancy; a hidden-map recall benefit is unverified.

Occupancy auxiliary at 5% flips: three paired training-seed differences [0.03125, 0.0, 0.015625]. Mean +1.6%. This reconstructs clean local occupancy; a hidden-map recall benefit is unverified.

| Architecture | 480-step success by seed (7, 17, 27) | Trainable parameters |
|---|---|---|
| diagonal | 48.8%, 48.0%, 49.6% | 146 |
| gru | 100.0%, 100.0%, 100.0% | 1138 |
| lstm | 50.0%, 100.0%, 100.0% | 1506 |
| register | 100.0%, 100.0%, 100.0% | 0 |
| ring | 100.0%, 100.0%, 100.0% | 274 |
| timescale | 100.0%, 100.0%, 100.0% | 402 |

Equal hidden width and training examples; unequal parameters and recurrent computation. GRU and the finite register reached the ceiling. A three-point connectome benefit cannot be resolved here.

| Arm | Final mean accuracy | Mean backward transfer | Replay sample bytes |
|---|---|---|---|
| balanced | 100.0% | +8.2% | 8928 |
| frozen | 66.7% | -50.0% | 0 |
| joint | 100.0% | +8.6% | 0 |
| lwf | 66.7% | +0.0% | 0 |
| reservoir | 100.0% | +12.1% | 8928 |
| sequential | 66.7% | -33.3% | 0 |

Replay bytes exclude Python bookkeeping. Joint training retains all prior data. These tasks use synthetic contextual cues.
