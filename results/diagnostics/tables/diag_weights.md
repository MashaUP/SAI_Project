### The semantic frontier planner with a weaker prior, at two sensor ranges (4 robots)

| Weight w of the plain frontier count | Steps 10 m | Δ steps - utility 10 m [95% CI] | p | Steps 5 m | Δ steps - utility 5 m [95% CI] | p |
|---|---|---|---|---|---|---|
| utility only (w → ∞) | 17.5 | - |  | 27.0 | - |  |
| 3 | 17.2 | -0.3 [-0.9, +0.3] | 1.000 | 27.3 | +0.3 [-0.1, +0.8] | 1.000 |
| 1 | 17.4 | -0.1 [-0.8, +0.8] | 1.000 | 27.4 | +0.4 [-0.3, +1.2] | 1.000 |
| 0.3 | 17.2 | -0.3 [-1.1, +0.5] | 1.000 | 28.6 | +1.6 [+0.5, +2.7] | 0.050 |
| 0.1 (default) | 18.1 | +0.6 [-0.4, +1.8] | 1.000 | 29.3 | +2.3 [+0.6, +4.0] | 0.060 |

Score of a frontier node: (semantic utility + w x utility) / (path cost + offset), so every frontier cell counts P(target | room type) + w. w = 0.1 is the baseline used everywhere else; a larger w weakens the prior, and w → ∞ is the utility planner. Paired with the utility planner on the same 100 episodes at the same range (training and all other results: 10 m); p Holm-corrected over the table.
