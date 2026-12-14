### Success rate for tighter step limits

| Method | 16 steps | 24 steps | 32 steps | 48 steps | 64 steps | 128 steps |
|---|---|---|---|---|---|---|
| **Ideal, 4 robots** | | | | | | |
| Full model (RTX 5070 run) | 69% | 83% | 93% | 98% | 99% | 100% |
| No prior | 66% | 84% | 92% | 98% | 99% | 100% |
| No prior, no rooms | 64% | 82% | 89% | 100% | 100% | 100% |
| Plain SAC critic | 70% | 82% | 91% | 98% | 100% | 100% |
| Full model (Colab run) | 67% | 83% | 89% | 98% | 100% | 100% |
| Semantic frontier | 59% | 78% | 87% | 90% | 99% | 100% |
| Nearest frontier | 53% | 70% | 79% | 92% | 99% | 100% |
| **2 robots** | | | | | | |
| Full model (RTX 5070 run) | 50% | 69% | 80% | 90% | 95% | 99% |
| No prior | 54% | 68% | 80% | 95% | 99% | 100% |
| No prior, no rooms | 56% | 72% | 83% | 95% | 99% | 100% |
| Plain SAC critic | 54% | 70% | 80% | 89% | 97% | 100% |
| Full model (Colab run) | 51% | 71% | 79% | 92% | 96% | 100% |
| Semantic frontier | 47% | 69% | 77% | 89% | 95% | 100% |
| Nearest frontier | 41% | 54% | 65% | 76% | 84% | 100% |
| **8 robots** | | | | | | |
| Full model (RTX 5070 run) | 76% | 90% | 97% | 100% | 100% | 100% |
| No prior | 76% | 91% | 96% | 100% | 100% | 100% |
| No prior, no rooms | 78% | 89% | 97% | 100% | 100% | 100% |
| Plain SAC critic | 79% | 91% | 99% | 100% | 100% | 100% |
| Full model (Colab run) | 79% | 93% | 98% | 100% | 100% | 100% |
| Semantic frontier | 60% | 78% | 86% | 97% | 99% | 100% |

Share of the 100 test episodes solved within L decisions. The policy has no notion of time, so this equals an evaluation with --max-steps L (checked on 100 episodes). Every table and figure can be redone for one limit with analyze.py --budget L.
