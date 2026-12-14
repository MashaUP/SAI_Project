# Evaluation suite `e2a`

Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, mean ± standard error, and share of episodes where the policy needs fewer steps.

| setting | policy | semantic | paired steps | policy fewer steps |
|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.559 / 15.3 | 1.00 / 0.557 / 18.1 | -2.8 ± 0.8 | 64% |
| E3, 2 robots | 1.00 / 0.541 / 19.9 | 1.00 / 0.521 / 22.5 | -2.7 ± 1.1 | 56% |
| E3, 8 robots | 1.00 / 0.628 / 11.8 | 1.00 / 0.575 / 16.6 | -4.8 ± 0.7 | 68% |
| E5, 20 m range | 1.00 / 0.554 / 16.1 | 1.00 / 0.586 / 16.6 | -0.6 ± 0.9 | 59% |
| E5, 50% drops, 2-step delay | 1.00 / 0.487 / 21.2 | 1.00 / 0.518 / 20.8 | +0.4 ± 1.2 | 45% |
| E6a, noisy semantics + fusion | 1.00 / 0.529 / 16.4 | 1.00 / 0.517 / 20.5 | -4.1 ± 1.1 | 59% |
| E6b, noisy semantics, no fusion | 0.98 / 0.391 / 27.6 | 0.85 / 0.291 / 45.5 | -17.9 ± 3.0 | 68% |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.464 / 21.8 | 1.00 / 0.497 / 21.4 | +0.4 ± 1.3 | 36% |
| Shuffled room labels, 4 robots | 1.00 / 0.565 / 15.4 | - | - | - |
| Shuffled room labels, 2 robots | 0.99 / 0.502 / 23.1 | - | - | - |
