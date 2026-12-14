### Second training seed: test results of every seed

| Method | Success seed 0 | Success seed 1 | SPL seed 0 | SPL seed 1 | Steps seed 0 | Steps seed 1 |
|---|---|---|---|---|---|---|
| **Ideal, 4 robots** | | | | | | |
| Full model (RTX 5070 run) | 93% | 88% | 0.551 | 0.504 | 13.8 | 14.2 |
| No prior | 92% | 93% | 0.525 | 0.578 | 14.2 | 13.0 |
| No prior, no rooms | 89% | 94% | 0.526 | 0.568 | 14.4 | 12.9 |
| Plain SAC critic | 91% | 93% | 0.587 | 0.594 | 13.6 | 13.4 |
| **2 robots** | | | | | | |
| Full model (RTX 5070 run) | 80% | 84% | 0.472 | 0.475 | 17.5 | 17.1 |
| No prior | 80% | 78% | 0.477 | 0.470 | 17.3 | 17.6 |
| No prior, no rooms | 83% | 77% | 0.509 | 0.465 | 16.6 | 17.0 |
| Plain SAC critic | 80% | 79% | 0.477 | 0.479 | 17.2 | 16.9 |
| **8 robots** | | | | | | |
| Full model (RTX 5070 run) | 97% | 96% | 0.606 | 0.598 | 11.8 | 11.7 |
| No prior | 96% | 99% | 0.606 | 0.640 | 11.7 | 11.4 |
| No prior, no rooms | 97% | 96% | 0.636 | 0.614 | 11.6 | 11.3 |
| Plain SAC critic | 99% | 99% | 0.654 | 0.671 | 11.5 | 11.2 |

Means over the 100 test maps. Seed 0 is the run of the main tables, seed 1 the same configuration trained again with --seed 1 (other initialization, sampling and training buildings).
