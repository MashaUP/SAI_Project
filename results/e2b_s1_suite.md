# Evaluation suite `e2b_s1`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.597 / 13.4 | 1.00 / 0.557 / 18.1 | -4.6 ± 0.8 | 65% |
| E3, 2 robots | 1.00 / 0.540 / 20.9 | 1.00 / 0.521 / 22.5 | -1.6 ± 1.3 | 60% |
| E3, 8 robots | 1.00 / 0.633 / 11.5 | 1.00 / 0.575 / 16.6 | -5.2 ± 0.7 | 74% |
| E5, 20 m range | 1.00 / 0.593 / 14.0 | 1.00 / 0.586 / 16.6 | -2.6 ± 0.8 | 64% |
| E5, 50% drops, 2-step delay | 1.00 / 0.504 / 19.5 | 1.00 / 0.518 / 20.8 | -1.3 ± 0.9 | 47% |
| E6a, noisy semantics + fusion | 1.00 / 0.550 / 15.4 | 1.00 / 0.517 / 20.5 | -5.1 ± 1.0 | 59% |
| E6b, noisy semantics, no fusion | 0.96 / 0.357 / 34.9 | 0.85 / 0.291 / 45.5 | -10.7 ± 2.7 | 67% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.465 / 20.7 | 1.00 / 0.497 / 21.4 | -0.6 ± 1.1 | 36% |
| Shuffled room labels, 4 robots | 1.00 / 0.597 / 13.4 | 1.00 / 0.512 / 20.2 | -6.8 ± 1.1 | 70% |
| Shuffled room labels, 2 robots | 1.00 / 0.540 / 20.9 | 1.00 / 0.504 / 25.7 | -4.8 ± 1.8 | 57% |
