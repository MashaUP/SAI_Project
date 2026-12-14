# Evaluation suite `e1`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.592 / 14.9 | 1.00 / 0.557 / 18.1 | -3.1 ± 1.0 | 70% |
| E3, 2 robots | 1.00 / 0.522 / 21.0 | 1.00 / 0.521 / 22.5 | -1.5 ± 1.5 | 62% |
| E3, 8 robots | 1.00 / 0.641 / 11.6 | 1.00 / 0.575 / 16.6 | -5.1 ± 0.8 | 73% |
| E5, 20 m range | 1.00 / 0.591 / 15.5 | 1.00 / 0.586 / 16.6 | -1.1 ± 1.0 | 60% |
| E5, 50% drops, 2-step delay | 1.00 / 0.541 / 17.7 | 1.00 / 0.518 / 20.8 | -3.1 ± 1.1 | 60% |
| E6a, noisy semantics + fusion | 1.00 / 0.555 / 15.3 | 1.00 / 0.517 / 20.5 | -5.2 ± 1.1 | 66% |
| E6b, noisy semantics, no fusion | 0.98 / 0.389 / 27.2 | 0.85 / 0.291 / 45.5 | -18.3 ± 3.2 | 71% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.479 / 20.9 | 1.00 / 0.497 / 21.4 | -0.4 ± 1.5 | 49% |
| Shuffled room labels, 4 robots | 0.99 / 0.553 / 16.4 | - | - | - |
| Shuffled room labels, 2 robots | 1.00 / 0.539 / 20.8 | - | - | - |
