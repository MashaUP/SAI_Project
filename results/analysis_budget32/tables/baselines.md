### Frontier baselines, ideal channel

| Planner | Robots | Success | SPL | Steps | Δ steps without claims [95% CI] | p |
|---|---|---|---|---|---|---|
| Semantic frontier | 2 | 77% | 0.447 ± 0.058 | 18.0 ± 2.0 | - |  |
| Nearest frontier | 2 | 65% | 0.360 ± 0.060 | 20.7 ± 2.1 | - |  |
| Semantic frontier | 4 | 87% | 0.509 ± 0.049 | 15.6 ± 1.9 | +1.1 [+0.2, +2.1] | 0.032 |
| Nearest frontier | 4 | 79% | 0.457 ± 0.053 | 17.1 ± 2.1 | +2.3 [+1.5, +3.2] | <0.001 |
| Semantic frontier | 8 | 86% | 0.520 ± 0.052 | 14.9 ± 2.0 | - |  |

Frontier claims stop two robots from heading to the same frontier. Δ = run without claims - run with claims on the same episode (positive: claims help), permutation test, Holm-corrected.
