# Evidence audit
PICO revision 7ccd50b0928092ebb5676b99b68306b6535a6d24, reports/REPORT.md and src/sonapse_pico/{runtime,env,standalone_eval}. The tier-1 export is a 129896-byte GRU-256 with packed storage expanded into float32 on load. Stage 4 reported 807/1000 clean completions and 46/500 at 5% independent flips across 50 local map bits. Mapper achieved 94.3% clean. Exploratory across training runs. The reported 108 microseconds concerns batch-one NumPy with warmup. The evaluator labels a final RSS snapshot as peak, which does not measure a high-water mark. Retain the original evaluator for replication. No license file in pinned tree; local reference excluded from redistribution.

## kjk/SONAPSE-central 23c39c025d2b4d9c4cb5dc03069bbc0eae512510
Source README excerpts, unverified for transfer to PICO2.


## kjk/SUPERMIX-central 0cee80b1fa805684d5f6219c92d8f22e177a7611
Source README excerpts, unverified for transfer to PICO2.


## New folder (13)/SONAPSE-PLATONIC 889921695ecf858cf42e09c2ee353fdda1c302c5
Source README excerpts, unverified for transfer to PICO2.


## hh d81e1471089ffce1b06c5e05b52f1e964dc6e562
Source README excerpts, unverified for transfer to PICO2.
- [Negative results](research/NEGATIVE_RESULTS.md), [limitations](research/LIMITATIONS.md), and [reproduction](research/REPRODUCIBILITY.md)
The instruments view exposes single-neuron interventions, editable source memories, training curves and five counterfactual trajectories. Goal fields set the desired endpoint for the next step. Save and load a session to replay its controls against the matching checkpoint.

## New folder (4) 6993e32e4e2d61fb466513fc10a3e521d8d5930b
Source README excerpts, unverified for transfer to PICO2.
**Open [the standalone laboratory](web/index.html)** directly from disk. Select a workspace, press Run or Single step, and use Reset / replay to repeat its input. Open Backend verification results for the measured seed distributions. The offline file includes trained parameters and benchmark summaries.
Open **Multistream imagination** and add several examples, files, a webcam or a direct video URL. The studio generates predictions up to 1920 × 1080 and retains the full visual observation archive in this browser. Pick a starting episode and a rollout horizon to imagine autonomously. [Studio controls, memory and replay](docs/MULTISTREAM.md).
Run `python -m sonapse_recursion.dashboard` from the project root and open the loopback address it prints. In Backend verification results select a study, enter a first seed and seed count, and press Run benchmark. The local worker records results under results/interactive. Opening the HTML directly provides the offline replay and recorded results.

## New folder (18) 1bb88d01f045e88828b2a522bd1d6faaa6cb1f75
Source README excerpts, unverified for transfer to PICO2.


## kjk
Source README excerpts, unverified for transfer to PICO2.
3. Run `nexus provision huggingface`.
## Reuse decisions
| Source and study | Measured evidence | Decision for PICO2 |
|---|---|---|
| SONAPSE/SUPERMIX central, Campaign II-A, pinned central revisions above | Protecting 15% of addressable weights reduced first-task MSE by 0.0694 versus random locking in eight fresh synthetic recall runs. | Promising for continual memory. Transfer to navigation unverified. |
| RECURSION scale replication, central Study II | 32-seed rollout RMSE 0.00221 versus 0.01707. Direction changed across separate dynamical systems. | Exploratory, require closed-loop control. |
| Supermix-Tether historical damage panel | Eight-seed double-damage advantage 16.99 points over IIT. Clean interval overlapped zero. | Context-specific. No multiple-expert runtime added. |
| SUPERMIX Campaign II-C | Hard routing gained 6.68 points versus dense replay but lost 3.87 on rotated markers. | Negative under context shift. |
| PLATONIC E05, E08, E11, E12, E15, revision above | E05 KD gain 0.144 (interval 0.132..0.154). E08 failed non-inferiority by roughly 30 points. E11 aligned graft failed to outperform plain linear graft. Replay plus snapshot KD difference -0.005 (-0.017..0.010). World connectome comparison -0.010. | Use soft KD and plain replay controls. Leave representation alignment and grafts out. Synthetic transfer scope. |
| PROMETHEAN transplantation/sonapse_reservoir, public README, revision unpinned | Five seeds; +0.012 versus shuffled/random, +0.0006 versus no recurrence. | Inconclusive for recurrent utility. Include a finite register. |
| PICO P2-001 | Current replay reproduces both clean and noisy episode success for the archived checkpoint. | Confirmed for fixed artifact and seed panel. Training replication pending. |

Central source: research/campaign_ii/BEST_SUPPORTED_MECHANISMS.md in both indexes. Hugging Face NEXUS-CROSSRESEARCH revision 9c3986f19d60aa9257da66e358e4562eb895988d is linked from that file. Remote receipt retrieval was unavailable through the web reader. NEXUS local schema was inspected. Direct checkpoint-level audits of all programmes remain incomplete.
