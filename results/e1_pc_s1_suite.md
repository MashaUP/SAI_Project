# Evaluation suite `e1_pc_s1`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.546 / 15.3 | 1.00 / 0.557 / 18.1 | -2.7 ± 0.8 | 60% |
| E3, 2 robots | 1.00 / 0.515 / 20.8 | 1.00 / 0.521 / 22.5 | -1.7 ± 1.5 | 64% |
| E3, 8 robots | 1.00 / 0.613 / 11.9 | 1.00 / 0.575 / 16.6 | -4.7 ± 0.8 | 73% |
| E5, 20 m range | 1.00 / 0.544 / 15.7 | 1.00 / 0.586 / 16.6 | -0.9 ± 0.8 | 53% |
| E5, 50% drops, 2-step delay | 1.00 / 0.482 / 20.2 | 1.00 / 0.518 / 20.8 | -0.6 ± 1.3 | 49% |
| E6a, noisy semantics + fusion | 1.00 / 0.500 / 17.3 | 1.00 / 0.517 / 20.5 | -3.2 ± 1.2 | 55% |
| E6b, noisy semantics, no fusion | 1.00 / 0.380 / 28.9 | 0.85 / 0.291 / 45.5 | -16.6 ± 2.6 | 78% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.467 / 19.6 | 1.00 / 0.497 / 21.4 | -1.7 ± 1.1 | 47% |
| Shuffled room labels, 4 robots | 1.00 / 0.533 / 16.8 | 1.00 / 0.512 / 20.2 | -3.5 ± 1.2 | 62% |
| Shuffled room labels, 2 robots | 0.98 / 0.486 / 23.7 | 1.00 / 0.504 / 25.7 | -2.0 ± 2.7 | 50% |
