# Evaluation suite `e2a_s1`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.603 / 13.7 | 1.00 / 0.557 / 18.1 | -4.4 ± 0.8 | 72% |
| E3, 2 robots | 1.00 / 0.526 / 21.8 | 1.00 / 0.521 / 22.5 | -0.7 ± 1.6 | 58% |
| E3, 8 robots | 1.00 / 0.645 / 11.4 | 1.00 / 0.575 / 16.6 | -5.2 ± 0.8 | 75% |
| E5, 20 m range | 1.00 / 0.603 / 14.4 | 1.00 / 0.586 / 16.6 | -2.2 ± 0.8 | 66% |
| E5, 50% drops, 2-step delay | 1.00 / 0.510 / 19.6 | 1.00 / 0.518 / 20.8 | -1.3 ± 1.1 | 56% |
| E6a, noisy semantics + fusion | 1.00 / 0.563 / 14.8 | 1.00 / 0.517 / 20.5 | -5.7 ± 1.1 | 61% |
| E6b, noisy semantics, no fusion | 0.97 / 0.382 / 29.6 | 0.85 / 0.291 / 45.5 | -15.9 ± 2.8 | 64% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.493 / 19.2 | 1.00 / 0.497 / 21.4 | -2.1 ± 1.1 | 53% |
| Shuffled room labels, 4 robots | 1.00 / 0.588 / 14.2 | 1.00 / 0.512 / 20.2 | -6.0 ± 1.1 | 71% |
| Shuffled room labels, 2 robots | 1.00 / 0.545 / 19.8 | 1.00 / 0.504 / 25.7 | -5.9 ± 2.1 | 60% |
