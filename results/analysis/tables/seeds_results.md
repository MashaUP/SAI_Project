### Second training seed: test results of every seed

| Method | Success seed 0 | Success seed 1 | Solved in ≤32 steps, seed 0 | Solved in ≤32 steps, seed 1 | SPL seed 0 | SPL seed 1 | Steps seed 0 | Steps seed 1 |
|---|---|---|---|---|---|---|---|---|
| **Ideal, 4 robots** | | | | | | | | |
| Full model (RTX 5070 run) | 100% | 100% | 93% | 88% | 0.575 | 0.546 | 14.7 | 15.3 |
| No prior | 100% | 100% | 92% | 93% | 0.559 | 0.603 | 15.3 | 13.7 |
| No prior, no rooms | 100% | 100% | 89% | 94% | 0.573 | 0.597 | 15.2 | 13.4 |
| Plain SAC critic | 100% | 100% | 91% | 93% | 0.624 | 0.622 | 14.5 | 14.3 |
| **2 robots** | | | | | | | | |
| Full model (RTX 5070 run) | 99% | 100% | 80% | 84% | 0.517 | 0.515 | 22.5 | 20.8 |
| No prior | 100% | 100% | 80% | 78% | 0.541 | 0.526 | 19.9 | 21.8 |
| No prior, no rooms | 100% | 100% | 83% | 77% | 0.567 | 0.540 | 19.4 | 20.9 |
| Plain SAC critic | 100% | 99% | 80% | 79% | 0.539 | 0.547 | 20.9 | 20.8 |
| **8 robots** | | | | | | | | |
| Full model (RTX 5070 run) | 100% | 100% | 97% | 96% | 0.619 | 0.613 | 11.9 | 11.9 |
| No prior | 100% | 100% | 96% | 99% | 0.628 | 0.645 | 11.8 | 11.4 |
| No prior, no rooms | 100% | 100% | 97% | 96% | 0.648 | 0.633 | 11.8 | 11.5 |
| Plain SAC critic | 100% | 100% | 99% | 99% | 0.661 | 0.678 | 11.5 | 11.2 |

Means over the 100 test maps. Seed 0 is the run of the main tables, seed 1 the same configuration trained again with --seed 1 (other initialization, sampling and training buildings). Solved in ≤32 steps: success with a 32-decision limit.
