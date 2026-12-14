# Evaluation suite `e1_pc`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.575 / 14.7 | 1.00 / 0.557 / 18.1 | -3.4 ± 0.9 | 65% |
| E3, 2 robots | 0.99 / 0.517 / 22.5 | 1.00 / 0.521 / 22.5 | -0.0 ± 1.8 | 59% |
| E3, 8 robots | 1.00 / 0.619 / 11.9 | 1.00 / 0.575 / 16.6 | -4.7 ± 0.7 | 69% |
| E5, 20 m range | 1.00 / 0.574 / 15.3 | 1.00 / 0.586 / 16.6 | -1.3 ± 0.9 | 60% |
| E5, 50% drops, 2-step delay | 1.00 / 0.511 / 19.6 | 1.00 / 0.518 / 20.8 | -1.2 ± 1.1 | 59% |
| E6a, noisy semantics + fusion | 1.00 / 0.521 / 16.6 | 1.00 / 0.517 / 20.5 | -3.9 ± 1.1 | 54% |
| E6b, noisy semantics, no fusion | 0.98 / 0.395 / 26.6 | 0.85 / 0.291 / 45.5 | -19.0 ± 3.1 | 70% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.500 / 18.8 | 1.00 / 0.497 / 21.4 | -2.6 ± 1.1 | 52% |
| Shuffled room labels, 4 robots | 0.99 / 0.563 / 16.2 | 1.00 / 0.512 / 20.2 | -4.1 ± 1.6 | 68% |
| Shuffled room labels, 2 robots | 0.96 / 0.463 / 27.3 | 1.00 / 0.504 / 25.7 | +1.6 ± 2.8 | 48% |
