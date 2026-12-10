### Test results, 4 robots, ideal channel (100 test maps)

| Method | Exp. | Success [95% CI] | SPL | Steps | Median steps [IQR] | Team distance (m) |
|---|---|---|---|---|---|---|
| Full model (RTX 5070 run) | E1 | 100% [96, 100] | 0.575 ± 0.035 | 14.7 ± 2.3 | 11 [7, 18] | 389 ± 59 |
| No prior | E2a | 100% [96, 100] | 0.559 ± 0.031 | 15.3 ± 2.4 | 12 [7, 20] | 396 ± 63 |
| No prior, no rooms | E2b | 100% [96, 100] | 0.573 ± 0.033 | 15.2 ± 2.2 | 11 [7, 21] | 392 ± 58 |
| Plain SAC critic | E4 | 100% [96, 100] | 0.624 ± 0.035 | 14.5 ± 2.3 | 11 [7, 18] | 372 ± 58 |
| Full model (Colab run) | E1 | 100% [96, 100] | 0.592 ± 0.037 | 14.9 ± 2.4 | 12 [6, 20] | 397 ± 65 |
| Semantic frontier | - | 100% [96, 100] | 0.557 ± 0.033 | 18.1 ± 3.0 | 14 [8, 23] | 436 ± 74 |
| Nearest frontier | - | 100% [96, 100] | 0.543 ± 0.029 | 20.2 ± 3.2 | 15 [8, 26] | 420 ± 67 |

Mean ± half-width of the 95% t interval. Steps: decisions until a robot reaches the target (128 when it fails). Team distance: path length summed over robots.
