### Ablations against the full model (RTX 5070 run), paired by episode

| Method | Success | SPL | Steps | Δ steps vs full [95% CI] | p | Δ SPL vs full [95% CI] | p |
|---|---|---|---|---|---|---|---|
| **Ideal, 4 robots** | | | | | | | |
| Full model (RTX 5070 run) | 100% | 0.575 | 14.7 | reference |  |  |  |
| No prior | 100% | 0.559 | 15.3 | +0.7 [-0.7, +2.3] | 1.000 | -0.016 [-0.049, +0.016] | 1.000 |
| No prior, no rooms | 100% | 0.573 | 15.2 | +0.5 [-0.8, +1.8] | 1.000 | -0.002 [-0.037, +0.035] | 1.000 |
| Plain SAC critic | 100% | 0.624 | 14.5 | -0.2 [-1.7, +1.3] | 1.000 | +0.049 [+0.011, +0.088] | 0.294 |
| **2 robots** | | | | | | | |
| Full model (RTX 5070 run) | 99% | 0.517 | 22.5 | reference |  |  |  |
| No prior | 100% | 0.541 | 19.9 | -2.6 [-6.4, +0.5] | 1.000 | +0.024 [-0.017, +0.067] | 1.000 |
| No prior, no rooms | 100% | 0.567 | 19.4 | -3.1 [-6.8, 0.0] | 1.000 | +0.050 [+0.004, +0.098] | 0.720 |
| Plain SAC critic | 100% | 0.539 | 20.9 | -1.6 [-5.5, +2.0] | 1.000 | +0.022 [-0.027, +0.071] | 1.000 |
| **8 robots** | | | | | | | |
| Full model (RTX 5070 run) | 100% | 0.619 | 11.9 | reference |  |  |  |
| No prior | 100% | 0.628 | 11.8 | -0.1 [-0.7, +0.3] | 1.000 | +0.009 [-0.015, +0.032] | 1.000 |
| No prior, no rooms | 100% | 0.648 | 11.8 | -0.2 [-0.7, +0.4] | 1.000 | +0.029 [+0.004, +0.056] | 0.546 |
| Plain SAC critic | 100% | 0.661 | 11.5 | -0.5 [-1.0, 0.0] | 1.000 | +0.042 [+0.018, +0.067] | 0.020 |
| **20 m comm. range** | | | | | | | |
| Full model (RTX 5070 run) | 100% | 0.574 | 15.3 | reference |  |  |  |
| No prior | 100% | 0.554 | 16.1 | +0.8 [-1.1, +2.8] | 1.000 | -0.020 [-0.056, +0.016] | 1.000 |
| No prior, no rooms | 100% | 0.579 | 15.7 | +0.5 [-1.2, +2.2] | 1.000 | +0.005 [-0.032, +0.042] | 1.000 |
| Plain SAC critic | 100% | 0.614 | 15.1 | -0.2 [-2.0, +1.7] | 1.000 | +0.040 [0.000, +0.080] | 0.877 |
| **50% drops, 2-step delay** | | | | | | | |
| Full model (RTX 5070 run) | 100% | 0.511 | 19.6 | reference |  |  |  |
| No prior | 100% | 0.487 | 21.2 | +1.6 [-0.5, +3.8] | 1.000 | -0.023 [-0.059, +0.012] | 1.000 |
| No prior, no rooms | 100% | 0.503 | 20.5 | +0.9 [-1.0, +2.8] | 1.000 | -0.008 [-0.039, +0.024] | 1.000 |
| Plain SAC critic | 100% | 0.524 | 18.6 | -1.0 [-2.8, +0.7] | 1.000 | +0.013 [-0.016, +0.041] | 1.000 |
| **Noisy semantics, fusion** | | | | | | | |
| Full model (RTX 5070 run) | 100% | 0.521 | 16.6 | reference |  |  |  |
| No prior | 100% | 0.529 | 16.4 | -0.2 [-1.7, +1.3] | 1.000 | +0.008 [-0.027, +0.044] | 1.000 |
| No prior, no rooms | 100% | 0.573 | 15.8 | -0.8 [-2.2, +0.5] | 1.000 | +0.053 [+0.018, +0.088] | 0.093 |
| Plain SAC critic | 100% | 0.598 | 14.5 | -2.0 [-3.6, -0.6] | 0.219 | +0.077 [+0.040, +0.115] | 0.001 |
| **Noisy semantics, no fusion** | | | | | | | |
| Full model (RTX 5070 run) | 98% | 0.395 | 26.6 | reference |  |  |  |
| No prior | 98% | 0.391 | 27.6 | +1.1 [-3.4, +5.5] | 1.000 | -0.004 [-0.042, +0.034] | 1.000 |
| No prior, no rooms | 93% | 0.333 | 35.3 | +8.8 [+4.0, +14.1] | 0.018 | -0.062 [-0.105, -0.019] | 0.109 |
| Plain SAC critic | 100% | 0.482 | 24.8 | -1.8 [-6.3, +3.1] | 1.000 | +0.088 [+0.041, +0.134] | 0.005 |
| **Drops, delay and noise** | | | | | | | |
| Full model (RTX 5070 run) | 100% | 0.500 | 18.8 | reference |  |  |  |
| No prior | 100% | 0.464 | 21.8 | +3.0 [+1.1, +4.9] | 0.056 | -0.036 [-0.070, -0.001] | 0.720 |
| No prior, no rooms | 100% | 0.487 | 21.4 | +2.6 [+0.6, +4.9] | 0.336 | -0.013 [-0.045, +0.020] | 1.000 |
| Plain SAC critic | 100% | 0.492 | 20.3 | +1.5 [-0.5, +3.8] | 1.000 | -0.008 [-0.041, +0.026] | 1.000 |

Δ = ablation - full model on the same episode; negative steps and positive SPL favour the ablation. 95% bootstrap interval; p: sign-flip permutation test on the mean, Holm-corrected over all ablation comparisons. All models are trained with 4 robots, an ideal channel and noise-free semantics; every other setting is zero-shot.
