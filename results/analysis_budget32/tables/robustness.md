### Full model and semantic frontier in every test setting

| Setting | Policy success | Policy SPL | Policy steps | Semantic success | Semantic SPL | Semantic steps | Δ steps [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| **Full model (RTX 5070 run)** | | | | | | | | |
| Ideal, 4 robots | 93% | 0.551 | 13.8 | 87% | 0.509 | 15.6 | -1.8 [-2.9, -0.6] | 0.066 |
| 2 robots | 80% | 0.472 | 17.5 | 77% | 0.447 | 18.0 | -0.5 [-1.9, +1.0] | 1.000 |
| 8 robots | 97% | 0.606 | 11.8 | 86% | 0.520 | 14.9 | -3.1 [-4.1, -2.2] | 0.002 |
| 20 m comm. range | 92% | 0.549 | 14.0 | 90% | 0.544 | 14.9 | -0.9 [-2.0, +0.3] | 1.000 |
| 50% drops, 2-step delay | 81% | 0.448 | 16.6 | 80% | 0.447 | 17.3 | -0.7 [-1.8, +0.6] | 1.000 |
| Noisy semantics, fusion | 89% | 0.483 | 15.0 | 78% | 0.447 | 16.5 | -1.5 [-2.6, -0.3] | 0.294 |
| Noisy semantics, no fusion | 73% | 0.340 | 17.7 | 55% | 0.237 | 21.5 | -3.8 [-5.2, -2.5] | 0.002 |
| Drops, delay and noise | 84% | 0.445 | 16.4 | 79% | 0.424 | 17.5 | -1.1 [-2.2, -0.1] | 1.000 |
| Shuffled room labels, 4 robots | 89% | 0.521 | 14.5 | 84% | 0.461 | 16.7 | -2.2 [-3.4, -0.9] | 0.021 |
| Shuffled room labels, 2 robots | 74% | 0.413 | 18.4 | 78% | 0.444 | 17.8 | +0.6 [-1.0, +2.1] | 1.000 |
| **Full model (Colab run)** | | | | | | | | |
| Ideal, 4 robots | 89% | 0.549 | 13.8 | 87% | 0.509 | 15.6 | -1.7 [-2.8, -0.6] | 0.081 |
| 2 robots | 79% | 0.463 | 17.1 | 77% | 0.447 | 18.0 | -0.9 [-2.3, +0.5] | 1.000 |
| 8 robots | 98% | 0.633 | 11.4 | 86% | 0.520 | 14.9 | -3.5 [-4.5, -2.7] | 0.002 |
| 20 m comm. range | 90% | 0.552 | 14.1 | 90% | 0.544 | 14.9 | -0.8 [-1.8, +0.2] | 1.000 |
| 50% drops, 2-step delay | 87% | 0.491 | 16.1 | 80% | 0.447 | 17.3 | -1.2 [-2.4, +0.1] | 1.000 |
| Noisy semantics, fusion | 90% | 0.512 | 14.5 | 78% | 0.447 | 16.5 | -2.0 [-3.1, -0.9] | 0.012 |
| Noisy semantics, no fusion | 75% | 0.339 | 18.1 | 55% | 0.237 | 21.5 | -3.4 [-4.7, -2.0] | 0.002 |
| Drops, delay and noise | 79% | 0.420 | 16.6 | 79% | 0.424 | 17.5 | -0.9 [-2.1, +0.3] | 1.000 |
| Shuffled room labels, 4 robots | 87% | 0.510 | 14.3 | 84% | 0.461 | 16.7 | -2.4 [-3.5, -1.2] | 0.004 |
| Shuffled room labels, 2 robots | 78% | 0.471 | 16.9 | 78% | 0.444 | 17.8 | -0.9 [-2.4, +0.6] | 1.000 |

Policies trained with 4 robots, ideal channel and noise-free semantics; every other setting is zero-shot. Δ = policy - semantic frontier, same test as in the policy vs semantic table.
