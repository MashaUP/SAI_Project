### Does the policy use the semantics? Test-time checks per training seed and pooled

| Planner | Change at test time | Robots | Δ steps after - before seed 0 [95% CI] | Δ steps after - before seed 1 [95% CI] | Δ steps after - before pooled [95% CI] | p | Δ SPL after - before pooled [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| **Semantic features zeroed at test, same trained model** | | | | | | | | |
| Full model (RTX 5070 run) | prior and rooms zeroed | 4 | +1.7 [+0.3, +3.4] | +1.5 [-0.5, +3.4] | +1.6 [+0.3, +3.0] | 0.181 | -0.041 [-0.072, -0.010] | 0.120 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 2 | -0.2 [-4.0, +3.0] | +4.3 [+1.0, +7.8] | +2.1 [-0.6, +4.6] | 1.000 | -0.064 [-0.098, -0.028] | 0.006 |
| Full model (RTX 5070 run) | prior and rooms zeroed | 8 | +0.2 [-0.5, +0.9] | +0.7 [-0.1, +1.5] | +0.4 [-0.2, +1.0] | 1.000 | -0.016 [-0.038, +0.006] | 1.000 |
| **Room labels shuffled at test, same episodes** | | | | | | | | |
| Full model (RTX 5070 run) | room labels shuffled | 4 | +1.5 [-0.4, +4.0] | +1.4 [0.0, +2.9] | +1.5 [+0.1, +3.0] | 0.377 | -0.013 [-0.039, +0.014] | 1.000 |
| Full model (RTX 5070 run) | room labels shuffled | 2 | +4.8 [-0.4, +9.8] | +2.9 [-1.2, +7.4] | +3.9 [+0.9, +7.1] | 0.172 | -0.041 [-0.074, -0.009] | 0.147 |
| No prior | room labels shuffled | 4 | 0.0 [-1.3, +1.5] | +0.6 [-0.3, +1.5] | +0.3 [-0.5, +1.2] | 1.000 | -0.004 [-0.023, +0.014] | 1.000 |
| No prior | room labels shuffled | 2 | +3.2 [+0.6, +6.2] | -2.0 [-4.7, +0.6] | +0.6 [-1.2, +2.4] | 1.000 | -0.010 [-0.036, +0.017] | 1.000 |
| No prior, no rooms | room labels shuffled | 4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 |
| No prior, no rooms | room labels shuffled | 2 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.000 | 0.000 [0.000, 0.000] | 1.000 |
| Plain SAC critic | room labels shuffled | 4 | +0.5 [-0.4, +1.3] | +0.2 [-0.7, +1.2] | +0.3 [-0.3, +0.9] | 1.000 | -0.012 [-0.028, +0.004] | 1.000 |
| Plain SAC critic | room labels shuffled | 2 | -1.2 [-3.7, +1.1] | +0.6 [-2.6, +3.7] | -0.3 [-1.9, +1.3] | 1.000 | -0.001 [-0.025, +0.023] | 1.000 |

Δ = after - before on the same episode (positive steps, negative SPL: the change hurts, so the policy was using that information). Seed k of one configuration is compared with seed k of the other on the same episodes. Pooled: the per-episode difference averaged over the seeds, 95% bootstrap interval over the test episodes and sign-flip permutation p, Holm-corrected over the pooled comparisons of the same family. The interval does not include training variance (two seeds cannot estimate it): agreement between the per-seed columns is the check for that.
