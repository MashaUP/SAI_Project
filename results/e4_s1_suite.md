# Evaluation suite `e4_s1`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.622 / 14.3 | 1.00 / 0.557 / 18.1 | -3.8 ± 1.0 | 74% |
| E3, 2 robots | 0.99 / 0.547 / 20.8 | 1.00 / 0.521 / 22.5 | -1.7 ± 1.7 | 61% |
| E3, 8 robots | 1.00 / 0.678 / 11.2 | 1.00 / 0.575 / 16.6 | -5.4 ± 0.8 | 73% |
| E5, 20 m range | 1.00 / 0.617 / 15.4 | 1.00 / 0.586 / 16.6 | -1.2 ± 0.9 | 69% |
| E5, 50% drops, 2-step delay | 1.00 / 0.504 / 19.8 | 1.00 / 0.518 / 20.8 | -1.0 ± 1.0 | 55% |
| E6a, noisy semantics + fusion | 1.00 / 0.589 / 15.4 | 1.00 / 0.517 / 20.5 | -5.0 ± 1.0 | 67% |
| E6b, noisy semantics, no fusion | 0.98 / 0.481 / 25.2 | 0.85 / 0.291 / 45.5 | -20.4 ± 3.1 | 79% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.477 / 21.0 | 1.00 / 0.497 / 21.4 | -0.3 ± 1.4 | 50% |
| Shuffled room labels, 4 robots | 1.00 / 0.616 / 14.5 | 1.00 / 0.512 / 20.2 | -5.7 ± 1.1 | 73% |
| Shuffled room labels, 2 robots | 1.00 / 0.538 / 21.4 | 1.00 / 0.504 / 25.7 | -4.3 ± 2.3 | 59% |
