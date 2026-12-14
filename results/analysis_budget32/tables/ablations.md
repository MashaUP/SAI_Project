### Ablations against the full model (RTX 5070 run), paired by episode

| Method | Success | SPL | Steps | Δ steps vs full [95% CI] | p | Δ SPL vs full [95% CI] | p |
|---|---|---|---|---|---|---|---|
| **Ideal, 4 robots** | | | | | | | |
| Full model (RTX 5070 run) | 93% | 0.551 | 13.8 | reference |  |  |  |
| No prior | 92% | 0.525 | 14.2 | +0.4 [-0.4, +1.3] | 1.000 | -0.027 [-0.063, +0.007] | 1.000 |
| No prior, no rooms | 89% | 0.526 | 14.4 | +0.6 [-0.3, +1.5] | 1.000 | -0.026 [-0.072, +0.020] | 1.000 |
| Plain SAC critic | 91% | 0.587 | 13.6 | -0.2 [-1.4, +0.8] | 1.000 | +0.036 [-0.011, +0.081] | 1.000 |
| **2 robots** | | | | | | | |
| Full model (RTX 5070 run) | 80% | 0.472 | 17.5 | reference |  |  |  |
| No prior | 80% | 0.477 | 17.3 | -0.2 [-1.8, +1.3] | 1.000 | +0.005 [-0.055, +0.064] | 1.000 |
| No prior, no rooms | 83% | 0.509 | 16.6 | -0.9 [-2.5, +0.6] | 1.000 | +0.037 [-0.022, +0.095] | 1.000 |
| Plain SAC critic | 80% | 0.477 | 17.2 | -0.3 [-1.8, +1.1] | 1.000 | +0.005 [-0.054, +0.063] | 1.000 |
| **8 robots** | | | | | | | |
| Full model (RTX 5070 run) | 97% | 0.606 | 11.8 | reference |  |  |  |
| No prior | 96% | 0.606 | 11.7 | -0.1 [-0.6, +0.3] | 1.000 | 0.000 [-0.029, +0.029] | 1.000 |
| No prior, no rooms | 97% | 0.636 | 11.6 | -0.2 [-0.6, +0.1] | 1.000 | +0.030 [-0.006, +0.066] | 1.000 |
| Plain SAC critic | 99% | 0.654 | 11.5 | -0.3 [-0.8, +0.1] | 1.000 | +0.048 [+0.022, +0.075] | 0.012 |
| **20 m comm. range** | | | | | | | |
| Full model (RTX 5070 run) | 92% | 0.549 | 14.0 | reference |  |  |  |
| No prior | 93% | 0.530 | 14.4 | +0.4 [-0.6, +1.5] | 1.000 | -0.019 [-0.064, +0.027] | 1.000 |
| No prior, no rooms | 90% | 0.541 | 14.2 | +0.2 [-0.7, +1.1] | 1.000 | -0.008 [-0.055, +0.038] | 1.000 |
| Plain SAC critic | 89% | 0.571 | 13.8 | -0.2 [-1.3, +0.9] | 1.000 | +0.021 [-0.027, +0.068] | 1.000 |
| **50% drops, 2-step delay** | | | | | | | |
| Full model (RTX 5070 run) | 81% | 0.448 | 16.6 | reference |  |  |  |
| No prior | 80% | 0.418 | 17.8 | +1.2 [+0.1, +2.2] | 0.777 | -0.030 [-0.072, +0.011] | 1.000 |
| No prior, no rooms | 83% | 0.448 | 16.9 | +0.3 [-0.7, +1.2] | 1.000 | -0.001 [-0.040, +0.039] | 1.000 |
| Plain SAC critic | 84% | 0.470 | 16.4 | -0.2 [-1.2, +0.8] | 1.000 | +0.021 [-0.017, +0.061] | 1.000 |
| **Noisy semantics, fusion** | | | | | | | |
| Full model (RTX 5070 run) | 89% | 0.483 | 15.0 | reference |  |  |  |
| No prior | 86% | 0.481 | 14.9 | -0.1 [-1.1, +0.8] | 1.000 | -0.002 [-0.047, +0.045] | 1.000 |
| No prior, no rooms | 87% | 0.523 | 14.4 | -0.6 [-1.5, +0.2] | 1.000 | +0.040 [-0.004, +0.085] | 1.000 |
| Plain SAC critic | 95% | 0.579 | 13.5 | -1.5 [-2.6, -0.5] | 0.176 | +0.096 [+0.050, +0.142] | 0.001 |
| **Noisy semantics, no fusion** | | | | | | | |
| Full model (RTX 5070 run) | 73% | 0.340 | 17.7 | reference |  |  |  |
| No prior | 69% | 0.329 | 18.3 | +0.6 [-0.7, +1.8] | 1.000 | -0.011 [-0.060, +0.037] | 1.000 |
| No prior, no rooms | 67% | 0.284 | 19.8 | +2.1 [+0.8, +3.4] | 0.058 | -0.056 [-0.107, -0.005] | 0.786 |
| Plain SAC critic | 77% | 0.426 | 16.4 | -1.2 [-2.4, -0.1] | 1.000 | +0.087 [+0.031, +0.141] | 0.059 |
| **Drops, delay and noise** | | | | | | | |
| Full model (RTX 5070 run) | 84% | 0.445 | 16.4 | reference |  |  |  |
| No prior | 80% | 0.399 | 18.0 | +1.6 [+0.6, +2.6] | 0.037 | -0.046 [-0.086, -0.006] | 0.590 |
| No prior, no rooms | 78% | 0.415 | 17.1 | +0.7 [-0.1, +1.5] | 1.000 | -0.030 [-0.069, +0.007] | 1.000 |
| Plain SAC critic | 81% | 0.436 | 17.1 | +0.7 [-0.3, +1.8] | 1.000 | -0.010 [-0.053, +0.033] | 1.000 |
| **Shuffled room labels, 4 robots** | | | | | | | |
| Full model (RTX 5070 run) | 89% | 0.521 | 14.5 | reference |  |  |  |
| No prior | 90% | 0.529 | 13.8 | -0.6 [-1.6, +0.3] | 1.000 | +0.008 [-0.031, +0.046] | 1.000 |
| No prior, no rooms | 89% | 0.526 | 14.4 | -0.1 [-1.0, +0.8] | 1.000 | +0.005 [-0.037, +0.046] | 1.000 |
| Plain SAC critic | 87% | 0.557 | 13.8 | -0.6 [-1.8, +0.4] | 1.000 | +0.036 [-0.006, +0.081] | 1.000 |
| **Shuffled room labels, 2 robots** | | | | | | | |
| Full model (RTX 5070 run) | 74% | 0.413 | 18.4 | reference |  |  |  |
| No prior | 77% | 0.441 | 18.2 | -0.1 [-1.7, +1.4] | 1.000 | +0.028 [-0.027, +0.084] | 1.000 |
| No prior, no rooms | 83% | 0.509 | 16.6 | -1.8 [-3.3, -0.3] | 0.637 | +0.096 [+0.039, +0.156] | 0.050 |
| Plain SAC critic | 82% | 0.487 | 16.6 | -1.8 [-3.5, -0.3] | 0.742 | +0.074 [+0.019, +0.129] | 0.312 |

Δ = ablation - full model on the same episode; negative steps and positive SPL favour the ablation. 95% bootstrap interval; p: sign-flip permutation test on the mean, Holm-corrected over all ablation comparisons. All models are trained with 4 robots, an ideal channel and noise-free semantics; every other setting is zero-shot.
