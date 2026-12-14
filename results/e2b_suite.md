# Evaluation suite `e2b`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.573 / 15.2 | 1.00 / 0.557 / 18.1 | -2.9 ± 0.8 | 61% |
| E3, 2 robots | 1.00 / 0.567 / 19.4 | 1.00 / 0.521 / 22.5 | -3.2 ± 1.1 | 64% |
| E3, 8 robots | 1.00 / 0.648 / 11.8 | 1.00 / 0.575 / 16.6 | -4.9 ± 0.8 | 72% |
| E5, 20 m range | 1.00 / 0.579 / 15.7 | 1.00 / 0.586 / 16.6 | -0.9 ± 0.8 | 56% |
| E5, 50% drops, 2-step delay | 1.00 / 0.503 / 20.5 | 1.00 / 0.518 / 20.8 | -0.3 ± 1.0 | 43% |
| E6a, noisy semantics + fusion | 1.00 / 0.573 / 15.8 | 1.00 / 0.517 / 20.5 | -4.7 ± 1.0 | 60% |
| E6b, noisy semantics, no fusion | 0.93 / 0.333 / 35.3 | 0.85 / 0.291 / 45.5 | -10.2 ± 3.4 | 54% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.487 / 21.4 | 1.00 / 0.497 / 21.4 | +0.1 ± 1.3 | 37% |
| Shuffled room labels, 4 robots | 1.00 / 0.573 / 15.2 | - | - | - |
| Shuffled room labels, 2 robots | 1.00 / 0.567 / 19.4 | - | - | - |
