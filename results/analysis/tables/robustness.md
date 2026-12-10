### Full model and semantic frontier in every test setting

| Setting | Policy success | Policy SPL | Policy steps | Semantic success | Semantic SPL | Semantic steps | Δ steps [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| **Full model (RTX 5070 run)** | | | | | | | | |
| Ideal, 4 robots | 100% | 0.575 | 14.7 | 100% | 0.557 | 18.1 | -3.4 [-5.2, -1.6] | 0.005 |
| 2 robots | 99% | 0.517 | 22.5 | 100% | 0.521 | 22.5 | 0.0 [-3.3, +3.7] | 1.000 |
| 8 robots | 100% | 0.619 | 11.9 | 100% | 0.575 | 16.6 | -4.7 [-6.3, -3.3] | 0.002 |
| 20 m comm. range | 100% | 0.574 | 15.3 | 100% | 0.586 | 16.6 | -1.3 [-3.1, +0.5] | 1.000 |
| 50% drops, 2-step delay | 100% | 0.511 | 19.6 | 100% | 0.518 | 20.8 | -1.2 [-3.4, +1.1] | 1.000 |
| Noisy semantics, fusion | 100% | 0.521 | 16.6 | 100% | 0.517 | 20.5 | -3.9 [-6.0, -1.9] | 0.009 |
| Noisy semantics, no fusion | 98% | 0.395 | 26.6 | 85% | 0.291 | 45.5 | -19.0 [-25.3, -13.1] | 0.002 |
| Drops, delay and noise | 100% | 0.500 | 18.8 | 100% | 0.497 | 21.4 | -2.6 [-4.8, -0.5] | 0.393 |
| **Full model (Colab run)** | | | | | | | | |
| Ideal, 4 robots | 100% | 0.592 | 14.9 | 100% | 0.557 | 18.1 | -3.1 [-5.2, -1.2] | 0.041 |
| 2 robots | 100% | 0.522 | 21.0 | 100% | 0.521 | 22.5 | -1.5 [-4.4, +1.4] | 1.000 |
| 8 robots | 100% | 0.641 | 11.6 | 100% | 0.575 | 16.6 | -5.1 [-6.7, -3.7] | 0.002 |
| 20 m comm. range | 100% | 0.591 | 15.5 | 100% | 0.586 | 16.6 | -1.1 [-2.9, +0.9] | 1.000 |
| 50% drops, 2-step delay | 100% | 0.541 | 17.7 | 100% | 0.518 | 20.8 | -3.1 [-5.4, -1.0] | 0.138 |
| Noisy semantics, fusion | 100% | 0.555 | 15.3 | 100% | 0.517 | 20.5 | -5.2 [-7.3, -3.2] | 0.002 |
| Noisy semantics, no fusion | 98% | 0.389 | 27.2 | 85% | 0.291 | 45.5 | -18.3 [-24.9, -12.1] | 0.002 |
| Drops, delay and noise | 100% | 0.479 | 20.9 | 100% | 0.497 | 21.4 | -0.4 [-3.3, +2.6] | 1.000 |

Policies trained with 4 robots, ideal channel and noise-free semantics; every other setting is zero-shot. Δ = policy - semantic frontier, same test as in the policy vs semantic table.
