### Semantic frontier that values the unknown (expected) against the utility frontier (4 robots)

| Sensor range | Steps utility | Steps semantic | Steps expected | Δ steps expected - utility [95% CI] | Δ SPL [95% CI] | p |
|---|---|---|---|---|---|---|
| 10 m | 17.5 | 18.1 | 16.8 | -0.7 [-1.5, +0.1] | +0.040 [+0.012, +0.067] | 0.230 |
| 5 m | 27.0 | 29.3 | 26.1 | -0.9 [-3.0, +0.9] | +0.021 [+0.002, +0.040] | 0.359 |

The expected planner is the semantic frontier (w = 0.1) with corridor and unknown frontier cells counted at the prior expected in an unseen room (mean over the non-corridor room types) instead of 0. Same 100 test episodes, paired with the utility planner at the same range; p Holm-corrected over the two ranges. A test per target category (100 episodes each) was run on macOS only.
