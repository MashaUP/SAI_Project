### Reward of an episode split into its terms (per robot, mean over episodes)

| Planner | Step penalty | Exploration (own frontiers, heading) | Exploration (team frontiers) | Novel area x relevance (own) | Novel area x relevance (team) | Target seen | Target reached | Area terms: prior - no prior |
|---|---|---|---|---|---|---|---|---|
| Full model (RTX 5070 run) | -7.33 | +6.25 | +6.58 | +0.54 | +1.03 | +4.95 | +20.00 | -0.01 |
| Full model (RTX 5070 run), seed 1 | -7.63 | +6.43 | +6.31 | +0.53 | +1.01 | +5.00 | +20.00 | +0.00 |
| No prior, no rooms | -7.58 | +6.88 | +7.19 | +0.56 | +1.08 | +4.95 | +20.00 | +0.00 |
| Semantic frontier | -9.04 | +5.51 | +6.88 | +0.47 | +0.91 | +4.90 | +20.00 | -0.07 |
| Semantic frontier, unknown at the expected prior | -8.38 | +5.57 | +6.85 | +0.47 | +0.92 | +4.90 | +20.00 | -0.05 |
| Utility frontier (no prior) | -8.73 | +5.91 | +7.26 | +0.48 | +0.94 | +4.90 | +20.00 | -0.11 |
| Nearest frontier | -10.09 | +7.15 | +8.23 | +0.49 | +0.96 | +4.90 | +20.00 | -0.10 |

Same weights as Episode.run, progress term left out. Last column: area terms with the prior minus the same terms computed as in the no-prior ablation (novel area x mean relevance).
