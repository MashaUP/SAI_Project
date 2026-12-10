### Team size: trained with 4 robots, tested with 2, 4 and 8

| Method | SPL 2 robots | SPL 4 robots | SPL 8 robots | Steps 2 robots | Steps 4 robots | Steps 8 robots |
|---|---|---|---|---|---|---|
| Full model (RTX 5070 run) | 0.517 | 0.575 | 0.619 | 22.5 | 14.7 | 11.9 |
| No prior | 0.541 | 0.559 | 0.628 | 19.9 | 15.3 | 11.8 |
| No prior, no rooms | 0.567 | 0.573 | 0.648 | 19.4 | 15.2 | 11.8 |
| Plain SAC critic | 0.539 | 0.624 | 0.661 | 20.9 | 14.5 | 11.5 |
| Semantic frontier | 0.521 | 0.557 | 0.575 | 22.5 | 18.1 | 16.6 |
| Nearest frontier | 0.471 | 0.543 | - | 31.6 | 20.2 | - |

Mean over the 100 test maps. The 95% intervals are in data/summary_by_setting.csv.
