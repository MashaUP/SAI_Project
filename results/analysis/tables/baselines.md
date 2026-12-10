### Frontier baselines, ideal channel

| Planner | Robots | Success | SPL | Steps | Δ steps without claims [95% CI] | p |
|---|---|---|---|---|---|---|
| Semantic frontier | 2 | 100% | 0.521 ± 0.039 | 22.5 ± 3.7 | - |  |
| Nearest frontier | 2 | 100% | 0.471 ± 0.037 | 31.6 ± 5.4 | - |  |
| Semantic frontier | 4 | 100% | 0.557 ± 0.033 | 18.1 ± 3.0 | +2.6 [+0.1, +5.4] | 0.060 |
| Nearest frontier | 4 | 100% | 0.543 ± 0.029 | 20.2 ± 3.2 | +4.0 [+2.7, +5.4] | <0.001 |
| Semantic frontier | 8 | 100% | 0.575 ± 0.036 | 16.6 ± 2.8 | - |  |

Frontier claims stop two robots from heading to the same frontier. Δ = run without claims - run with claims on the same episode (positive: claims help), permutation test, Holm-corrected.
