### Does the policy use the semantics? Test-time checks per training seed and pooled

| Planner | Change at test time | Robots | Δ steps after - before seed 0 [95% CI] | Δ steps after - before seed 1 [95% CI] | Δ steps after - before pooled [95% CI] | p | Δ SPL after - before pooled [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| **Semantic features zeroed at test, same trained model** | | | | | | | | |
| Full model (RTX 5070 run) | prior and rooms zeroed | 4 | +1.0 [+0.1, +2.0] | +1.2 [-0.2, +2.5] | +1.1 [+0.2, +2.1] | 0.199 | -0.047 [-0.086, -0.008] | 0.188 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 2 | +0.9 [-0.6, +2.3] | +1.9 [+0.4, +3.4] | +1.4 [+0.2, +2.5] | 0.199 | -0.087 [-0.132, -0.042] | 0.002 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 8 | +0.2 [-0.4, +0.9] | +0.6 [0.0, +1.2] | +0.4 [-0.1, +0.9] | 0.916 | -0.020 [-0.048, +0.008] | 1.000 |
| **Room labels shuffled at test, same episodes** | | | | | | | | |
| Full model (RTX 5070 run) | room labels shuffled | 4 | +0.7 [-0.3, +1.6] | +1.3 [+0.2, +2.5] | +1.0 [+0.2, +1.8] | 0.196 | -0.029 [-0.061, +0.002] | 0.470 |
| Full model (RTX 5070 run) | room labels shuffled | 2 | +0.8 [-0.7, +2.3] | +1.2 [-0.1, +2.4] | +1.0 [0.0, +2.1] | 0.549 | -0.054 [-0.095, -0.013] | 0.118 |
| No prior | room labels shuffled | 4 | -0.4 [-1.3, +0.5] | +0.6 [-0.1, +1.3] | +0.1 [-0.5, +0.7] | 1.000 | -0.013 [-0.039, +0.010] | 1.000 |
| No prior | room labels shuffled | 2 | +0.9 [-0.3, +2.2] | -0.5 [-1.9, +0.8] | +0.2 [-0.7, +1.2] | 1.000 | -0.009 [-0.044, +0.026] | 1.000 |
| No prior, no rooms | room labels shuffled | 4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 |
| No prior, no rooms | room labels shuffled | 2 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 |
| Plain SAC critic | room labels shuffled | 4 | +0.3 [-0.4, +0.9] | -0.1 [-0.6, +0.5] | +0.1 [-0.3, +0.5] | 1.000 | -0.024 [-0.045, -0.002] | 0.276 |
| Plain SAC critic | room labels shuffled | 2 | -0.6 [-1.8, +0.5] | +0.3 [-0.9, +1.6] | -0.2 [-1.0, +0.6] | 1.000 | +0.003 [-0.027, +0.033] | 1.000 |

Δ = after - before on the same episode (positive steps, negative SPL: the change hurts, so the policy was using that information). Seed k of one configuration is compared with seed k of the other on the same episodes. Pooled: the per-episode difference averaged over the seeds, 95% bootstrap interval over the test episodes and sign-flip permutation p, Holm-corrected over the pooled comparisons of the same family. The interval does not include training variance (two seeds cannot estimate it): agreement between the per-seed columns is the check for that.
