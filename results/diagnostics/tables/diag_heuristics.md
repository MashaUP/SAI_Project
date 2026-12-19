### What the prior is worth to the hand-made semantic planner

| Robots | Nearest steps | Utility steps | Semantic steps | Δ steps utility - nearest [95% CI] | p | Δ steps semantic - utility [95% CI] | p | Δ SPL semantic - utility [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 2 | 31.6 | 22.0 | 22.5 | -9.5 [-12.3, -7.0] | <0.001 | +0.5 [-1.2, +2.1] | 1.000 | -0.014 [-0.038, +0.011] |
| 4 | 20.2 | 17.5 | 18.1 | -2.7 [-4.2, -1.3] | <0.001 | +0.6 [-0.4, +1.8] | 1.000 | -0.005 [-0.027, +0.017] |
| 8 | 16.7 | 16.2 | 16.6 | -0.5 [-1.5, +0.5] | 1.000 | +0.5 [-0.7, +1.6] | 1.000 | -0.014 [-0.044, +0.016] |

Utility frontier: the semantic frontier planner with the prior switched off (frontiers ranked by utility over path cost). Paired over the same 100 episodes; p Holm-corrected over the six tests.
