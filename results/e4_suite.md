# Evaluation suite `e4`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.624 / 14.5 | 1.00 / 0.557 / 18.1 | -3.6 ± 0.7 | 69% |
| E3, 2 robots | 1.00 / 0.539 / 20.9 | 1.00 / 0.521 / 22.5 | -1.6 ± 1.4 | 58% |
| E3, 8 robots | 1.00 / 0.661 / 11.5 | 1.00 / 0.575 / 16.6 | -5.2 ± 0.8 | 71% |
| E5, 20 m range | 1.00 / 0.614 / 15.1 | 1.00 / 0.586 / 16.6 | -1.5 ± 0.8 | 68% |
| E5, 50% drops, 2-step delay | 1.00 / 0.524 / 18.6 | 1.00 / 0.518 / 20.8 | -2.2 ± 1.1 | 53% |
| E6a, noisy semantics + fusion | 1.00 / 0.598 / 14.5 | 1.00 / 0.517 / 20.5 | -6.0 ± 1.0 | 70% |
| E6b, noisy semantics, no fusion | 1.00 / 0.482 / 24.8 | 0.85 / 0.291 / 45.5 | -20.8 ± 3.2 | 81% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.492 / 20.3 | 1.00 / 0.497 / 21.4 | -1.0 ± 1.2 | 54% |
| Shuffled room labels, 4 robots | 1.00 / 0.606 / 14.9 | - | - | - |
| Shuffled room labels, 2 robots | 1.00 / 0.545 / 19.7 | - | - | - |
