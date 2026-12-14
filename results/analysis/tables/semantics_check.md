### Does the policy use the semantics? Test-time checks, paired by episode

| Planner | Change at test time | Robots | Steps before | Steps after | Δ steps [95% CI] | p | Δ SPL [95% CI] | p | Δ success (pp) |
|---|---|---|---|---|---|---|---|---|---|
| **Semantic features zeroed at test, same trained model** | | | | | | | | | |
| Full model (RTX 5070 run) | prior zeroed | 4 | 14.7 | 14.4 | -0.2 [-1.1, +0.5] | 1.000 | +0.003 [-0.020, +0.026] | 1.000 | 0 |
| Full model (RTX 5070 run) | prior zeroed | 2 | 22.5 | 21.1 | -1.4 [-4.2, +0.4] | 1.000 | +0.004 [-0.016, +0.024] | 1.000 | +1 |
| Full model (RTX 5070 run) | prior zeroed | 8 | 11.9 | 12.0 | 0.0 [-0.2, +0.3] | 1.000 | +0.007 [-0.007, +0.021] | 1.000 | 0 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 4 | 14.7 | 16.4 | +1.7 [+0.3, +3.4] | 0.399 | -0.038 [-0.077, +0.001] | 0.816 | 0 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 2 | 22.5 | 22.3 | -0.2 [-4.0, +3.0] | 1.000 | -0.053 [-0.094, -0.010] | 0.298 | +1 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 8 | 11.9 | 12.1 | +0.2 [-0.5, +0.9] | 1.000 | -0.009 [-0.037, +0.021] | 1.000 | 0 |
| **Room labels shuffled at test, same episodes** | | | | | | | | | |
| Full model (Colab run) | room labels shuffled | 4 | 14.9 | 16.4 | +1.5 [-0.5, +4.1] | 1.000 | -0.039 [-0.076, -0.004] | 0.553 | -1 |
| Full model (Colab run) | room labels shuffled | 2 | 21.0 | 20.8 | -0.2 [-3.0, +2.6] | 1.000 | +0.017 [-0.018, +0.050] | 1.000 | 0 |
| Full model (RTX 5070 run) | room labels shuffled | 4 | 14.7 | 16.2 | +1.5 [-0.4, +4.0] | 1.000 | -0.012 [-0.050, +0.027] | 1.000 | -1 |
| Full model (RTX 5070 run) | room labels shuffled | 2 | 22.5 | 27.3 | +4.8 [-0.4, +9.8] | 0.958 | -0.054 [-0.099, -0.009] | 0.360 | -3 |
| No prior | room labels shuffled | 4 | 15.3 | 15.4 | 0.0 [-1.3, +1.5] | 1.000 | +0.007 [-0.022, +0.035] | 1.000 | 0 |
| No prior | room labels shuffled | 2 | 19.9 | 23.1 | +3.2 [+0.6, +6.2] | 0.399 | -0.039 [-0.079, -0.001] | 0.746 | -1 |
| No prior, no rooms | room labels shuffled | 4 | 15.2 | 15.2 | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 0 |
| No prior, no rooms | room labels shuffled | 2 | 19.4 | 19.4 | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 | 0 |
| Plain SAC critic | room labels shuffled | 4 | 14.5 | 14.9 | +0.5 [-0.4, +1.3] | 1.000 | -0.018 [-0.041, +0.006] | 1.000 | 0 |
| Plain SAC critic | room labels shuffled | 2 | 20.9 | 19.7 | -1.2 [-3.7, +1.1] | 1.000 | +0.006 [-0.024, +0.038] | 1.000 | 0 |
| Semantic frontier | room labels shuffled | 4 | 18.1 | 20.2 | +2.1 [+0.7, +3.7] | 0.076 | -0.045 [-0.073, -0.017] | 0.043 | 0 |
| Semantic frontier | room labels shuffled | 2 | 22.5 | 25.7 | +3.2 [+0.6, +6.1] | 0.399 | -0.016 [-0.044, +0.010] | 1.000 | 0 |

Δ = after - before on the same episode, 95% bootstrap interval; p: sign-flip permutation test, Holm-corrected over the table. Zeroed: the prior (relevance, semantic utility) and, with rooms, the room one-hot are set to zero for a model trained with them. Shuffled: every non-corridor room type is replaced by another one, so objects are no longer in the rooms the prior expects; building, objects, target and start poses are unchanged.
