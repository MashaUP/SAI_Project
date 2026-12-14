### Test results, 4 robots, ideal channel (100 test maps)

| Method | Exp. | Success [95% CI] | SPL | Steps | Median steps [IQR] | Team distance (m) |
|---|---|---|---|---|---|---|
| Full model (RTX 5070 run) | E1 | 93% [86, 97] | 0.551 ± 0.044 | 13.8 ± 1.8 | 11 [7, 18] | 389 ± 59 |
| No prior | E2a | 92% [85, 96] | 0.525 ± 0.042 | 14.2 ± 1.8 | 12 [7, 20] | 396 ± 63 |
| No prior, no rooms | E2b | 89% [81, 94] | 0.526 ± 0.048 | 14.4 ± 1.9 | 11 [7, 21] | 392 ± 58 |
| Plain SAC critic | E4 | 91% [84, 95] | 0.587 ± 0.048 | 13.6 ± 1.8 | 11 [7, 18] | 372 ± 58 |
| Full model (Colab run) | E1 | 89% [81, 94] | 0.549 ± 0.051 | 13.8 ± 1.9 | 12 [6, 20] | 397 ± 65 |
| Semantic frontier | - | 87% [79, 92] | 0.509 ± 0.049 | 15.6 ± 1.9 | 14 [8, 23] | 436 ± 74 |
| Nearest frontier | - | 79% [70, 86] | 0.457 ± 0.053 | 17.1 ± 2.1 | 15 [8, 26] | 420 ± 67 |

Mean ± half-width of the 95% t interval. Steps: decisions until a robot reaches the target (32 when it fails). Team distance: path length summed over robots.
