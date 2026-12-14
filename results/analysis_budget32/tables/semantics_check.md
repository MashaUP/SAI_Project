### Does the policy use the semantics? Test-time checks, paired by episode

| Planner | Change at test time | Robots | Steps before | Steps after | Δ steps [95% CI] | p | Δ SPL [95% CI] | p | Δ success (pp) |
|---|---|---|---|---|---|---|---|---|---|
| **Semantic features zeroed at test, same trained model** | | | | | | | | | |
| Full model (RTX 5070 run) | prior zeroed | 4 | 13.8 | 13.5 | -0.3 [-1.2, +0.4] | 1.000 | -0.006 [-0.034, +0.022] | 1.000 | -1 |
| Full model (RTX 5070 run) | prior zeroed | 2 | 17.5 | 17.3 | -0.2 [-1.0, +0.5] | 1.000 | -0.005 [-0.031, +0.021] | 1.000 | -1 |
| Full model (RTX 5070 run) | prior zeroed | 8 | 11.8 | 11.8 | 0.0 [-0.2, +0.1] | 1.000 | -0.002 [-0.024, +0.017] | 1.000 | -2 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 4 | 13.8 | 14.8 | +1.0 [+0.1, +2.0] | 0.580 | -0.054 [-0.101, -0.008] | 0.365 | -6 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 2 | 17.5 | 18.4 | +0.9 [-0.6, +2.3] | 1.000 | -0.084 [-0.138, -0.030] | 0.063 | -5 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 8 | 11.8 | 12.0 | +0.2 [-0.4, +0.9] | 1.000 | -0.009 [-0.045, +0.029] | 1.000 | 0 |
| **Room labels shuffled at test, same episodes** | | | | | | | | | |
| Full model (Colab run) | room labels shuffled | 4 | 13.8 | 14.3 | +0.5 [-0.6, +1.6] | 1.000 | -0.039 [-0.088, +0.009] | 1.000 | -2 |
| Full model (Colab run) | room labels shuffled | 2 | 17.1 | 16.9 | -0.2 [-1.3, +0.9] | 1.000 | +0.008 [-0.039, +0.052] | 1.000 | -1 |
| Full model (RTX 5070 run) | room labels shuffled | 4 | 13.8 | 14.5 | +0.7 [-0.3, +1.6] | 1.000 | -0.031 [-0.074, +0.012] | 1.000 | -4 |
| Full model (RTX 5070 run) | room labels shuffled | 2 | 17.5 | 18.4 | +0.8 [-0.7, +2.3] | 1.000 | -0.059 [-0.112, -0.006] | 0.492 | -6 |
| No prior | room labels shuffled | 4 | 14.2 | 13.8 | -0.4 [-1.3, +0.5] | 1.000 | +0.004 [-0.032, +0.038] | 1.000 | -2 |
| No prior | room labels shuffled | 2 | 17.3 | 18.2 | +0.9 [-0.3, +2.2] | 1.000 | -0.036 [-0.085, +0.011] | 1.000 | -3 |
| No prior, no rooms | room labels shuffled | 4 | 14.4 | 14.4 | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 0 |
| No prior, no rooms | room labels shuffled | 2 | 16.6 | 16.6 | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 0 |
| Plain SAC critic | room labels shuffled | 4 | 13.6 | 13.8 | +0.3 [-0.4, +0.9] | 1.000 | -0.030 [-0.058, -0.002] | 0.507 | -4 |
| Plain SAC critic | room labels shuffled | 2 | 17.2 | 16.6 | -0.6 [-1.8, +0.5] | 1.000 | +0.010 [-0.026, +0.048] | 1.000 | +2 |
| Semantic frontier | room labels shuffled | 4 | 15.6 | 16.7 | +1.1 [+0.4, +1.9] | 0.081 | -0.048 [-0.083, -0.016] | 0.073 | -3 |
| Semantic frontier | room labels shuffled | 2 | 18.0 | 17.8 | -0.2 [-0.8, +0.5] | 1.000 | -0.003 [-0.042, +0.034] | 1.000 | +1 |

Δ = after - before on the same episode, 95% bootstrap interval; p: sign-flip permutation test, Holm-corrected over the table. Zeroed: the prior (relevance, semantic utility) and, with rooms, the room one-hot are set to zero for a model trained with them. Shuffled: every non-corridor room type is replaced by another one, so objects are no longer in the rooms the prior expects; building, objects, target and start poses are unchanged.
