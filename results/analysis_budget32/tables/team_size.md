### Team size: trained with 4 robots, tested with 2, 4 and 8

| Method | SPL 2 robots | SPL 4 robots | SPL 8 robots | Steps 2 robots | Steps 4 robots | Steps 8 robots |
|---|---|---|---|---|---|---|
| Full model (RTX 5070 run) | 0.472 | 0.551 | 0.606 | 17.5 | 13.8 | 11.8 |
| No prior | 0.477 | 0.525 | 0.606 | 17.3 | 14.2 | 11.7 |
| No prior, no rooms | 0.509 | 0.526 | 0.636 | 16.6 | 14.4 | 11.6 |
| Plain SAC critic | 0.477 | 0.587 | 0.654 | 17.2 | 13.6 | 11.5 |
| Semantic frontier | 0.447 | 0.509 | 0.520 | 18.0 | 15.6 | 14.9 |
| Nearest frontier | 0.360 | 0.457 | - | 20.7 | 17.1 | - |

Mean over the 100 test maps. The 95% intervals are in data/summary_by_setting.csv.
