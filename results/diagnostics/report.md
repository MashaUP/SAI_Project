# Why does the policy use the semantics so little?

Test-time diagnostics on the trained checkpoints, written by `scripts/diagnose_semantics.py report`. Ideal channel, noise-free semantics, 100 test maps, same episodes for every planner.

### What the prior is worth to the hand-made semantic planner

| Robots | Nearest steps | Utility steps | Semantic steps | Δ steps utility - nearest [95% CI] | p | Δ steps semantic - utility [95% CI] | p | Δ SPL semantic - utility [95% CI] |
|---|---|---|---|---|---|---|---|---|
| 2 | 31.6 | 22.0 | 22.5 | -9.5 [-12.3, -7.0] | <0.001 | +0.5 [-1.2, +2.1] | 1.000 | -0.014 [-0.038, +0.011] |
| 4 | 20.2 | 17.5 | 18.1 | -2.7 [-4.2, -1.3] | <0.001 | +0.6 [-0.4, +1.8] | 1.000 | -0.005 [-0.027, +0.017] |
| 8 | 16.7 | 16.2 | 16.6 | -0.5 [-1.5, +0.5] | 1.000 | +0.5 [-0.7, +1.6] | 1.000 | -0.014 [-0.044, +0.016] |

Utility frontier: the semantic frontier planner with the prior switched off (frontiers ranked by utility over path cost). Paired over the same 100 episodes; p Holm-corrected over the six tests.

### The semantic frontier planner with a weaker prior, at two sensor ranges (4 robots)

| Weight w of the plain frontier count | Steps 10 m | Δ steps - utility 10 m [95% CI] | p | Steps 5 m | Δ steps - utility 5 m [95% CI] | p |
|---|---|---|---|---|---|---|
| utility only (w → ∞) | 17.5 | - |  | 27.0 | - |  |
| 3 | 17.2 | -0.3 [-0.9, +0.3] | 1.000 | 27.3 | +0.3 [-0.1, +0.8] | 1.000 |
| 1 | 17.4 | -0.1 [-0.8, +0.8] | 1.000 | 27.4 | +0.4 [-0.3, +1.2] | 1.000 |
| 0.3 | 17.2 | -0.3 [-1.1, +0.5] | 1.000 | 28.6 | +1.6 [+0.5, +2.7] | 0.050 |
| 0.1 (default) | 18.1 | +0.6 [-0.4, +1.8] | 1.000 | 29.3 | +2.3 [+0.6, +4.0] | 0.060 |

Score of a frontier node: (semantic utility + w x utility) / (path cost + offset), so every frontier cell counts P(target | room type) + w. w = 0.1 is the baseline used everywhere else; a larger w weakens the prior, and w → ∞ is the utility planner. Paired with the utility planner on the same 100 episodes at the same range (training and all other results: 10 m); p Holm-corrected over the table.

### Semantic frontier that values the unknown (expected) against the utility frontier (4 robots)

| Sensor range | Steps utility | Steps semantic | Steps expected | Δ steps expected - utility [95% CI] | Δ SPL [95% CI] | p |
|---|---|---|---|---|---|---|
| 10 m | 17.5 | 18.1 | 16.8 | -0.7 [-1.5, +0.1] | +0.040 [+0.012, +0.067] | 0.230 |
| 5 m | 27.0 | 29.3 | 26.1 | -0.9 [-3.0, +0.9] | +0.021 [+0.002, +0.040] | 0.359 |

The expected planner is the semantic frontier (w = 0.1) with corridor and unknown frontier cells counted at the prior expected in an unseen room (mean over the non-corridor room types) instead of 0. Same 100 test episodes, paired with the utility planner at the same range; p Holm-corrected over the two ranges. A test per target category (100 episodes each) was run on macOS only.

### When the team first sees the target's room and the target (4 robots)

| Planner | Sensor range | Steps | Room of the target seen | Target seen | Gap (mean) | Gap (median) | Gap ≤ 1 decision | Relevance of the area explored [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Full model (RTX 5070 run) | 10 m | 14.7 | 10.8 | 12.9 | 2.2 | 2 | 40% | 0.98 [0.84, 1.11] |
| Full model (RTX 5070 run), seed 1 | 10 m | 15.3 | 11.8 | 13.5 | 1.7 | 1 | 51% | 1.02 [0.88, 1.15] |
| No prior, no rooms | 10 m | 15.2 | 10.7 | 13.6 | 3.1 | 2 | 38% | 0.97 [0.83, 1.10] |
| Semantic frontier | 10 m | 18.1 | 13.9 | 17.1 | 3.2 | 3 | 35% | 1.01 [0.87, 1.15] |
| Semantic frontier, unknown at the expected prior | 10 m | 16.8 | 13.0 | 15.8 | 2.7 | 2 | 37% | 1.01 [0.87, 1.15] |
| Utility frontier (no prior) | 10 m | 17.5 | 13.3 | 16.5 | 3.2 | 3 | 36% | 0.99 [0.85, 1.12] |
| Nearest frontier | 10 m | 20.2 | 15.1 | 18.9 | 4.1 | 3 | 23% | 1.00 [0.85, 1.14] |
| Semantic frontier | 5 m | 29.3 | 23.5 | 27.0 | 5.2 | 4 | 26% | 1.59 [1.21, 1.98] |
| Semantic frontier, unknown at the expected prior | 5 m | 26.1 | 20.7 | 24.8 | 4.7 | 3 | 29% | 1.54 [1.16, 1.92] |
| Utility frontier (no prior) | 5 m | 27.0 | 22.2 | 26.1 | 4.6 | 3 | 27% | 1.57 [1.18, 1.96] |

Decision steps. Room of the target seen: first decision after which the team has observed a cell of a room that holds an instance of the target category (its room type is then known). Gap: target seen minus room seen, the only time in which the room label can steer the search. Relevance of the area explored: mean P(target | room type) of the free cells known when the target is first seen, divided by that of the whole building (1: no preference; compare planners at the same range, since the target's own room weighs more when less is explored).

### How much the prior narrows the search (mean over the 100 test episodes)

| Quantity | Mean |
|---|---|
| Instances of the target category | 3.5 |
| Rooms that hold one | 3.5 |
| Free area in those rooms | 16% |
| Free area in rooms whose prior for the target is ≥ 0.5 | 15% |

Ground truth of the test buildings. Success needs any instance of the target category.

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

### Which inputs drive the decisions: share of decisions whose chosen node changes

| Input changed | Full model (RTX 5070 run) search | Full model (RTX 5070 run) target known | Full model (RTX 5070 run), seed 1 search | Full model (RTX 5070 run), seed 1 target known | No prior, no rooms search | No prior, no rooms target known |
|---|---|---|---|---|---|---|
| node position (dx, dy) | 9% | 6% | 6% | 5% | 12% | 7% |
| frontier utility and directions | 83% | 61% | 80% | 54% | 87% | 60% |
| headings already observed | 13% | 14% | 17% | 14% | 7% | 7% |
| guidepost (path to the nearest frontier or goal) | 10% | 44% | 9% | 37% | 13% | 45% |
| teammate positions | 12% | 8% | 13% | 8% | 17% | 8% |
| prior (semantic utility, relevance) | 6% | 24% | 5% | 20% | 0% | 0% |
| room type (one-hot, moved across the nodes) | 37% | 29% | 35% | 19% | 0% | 0% |
| target found (goal flags) | 0% | 27% | 0% | 29% | 0% | 31% |
| room names (renamed, corridors kept) | 20% | 30% | 19% | 28% | 0% | 0% |
| target category (swapped) | 20% | - | 17% | - | 18% | - |

Greedy policy on the 100 test episodes (4 robots). At every decision each input group is shuffled across the nodes of the graph (3 times), the robot's own node unchanged. Room names: every room type but corridor renamed as in the shuffled-labels check (kitchens read as, say, bathrooms), corridors and layout unchanged. Target: another category. In both, relevance and semantic utility are recomputed. Search: decisions before the target is seen; target known: after.

### What the candidate nodes look like during the search (share of decisions)

| Search decisions | Full model (RTX 5070 run) | Full model (RTX 5070 run), seed 1 | No prior, no rooms |
|---|---|---|---|
| candidates differ in prior features | 47% | 46% | 45% |
| candidates differ in room type | 79% | 79% | 79% |
| candidates differ in frontier utility | 89% | 89% | 90% |
| some frontier lies in a relevant room | 57% | 56% | 60% |
| chosen node is on the guidepost path | 21% | 21% | 24% |
| chosen node has the highest utility | 70% | 72% | 75% |
| chosen node has the highest prior, when they differ | 67% | 70% | 70% |

Candidates: the neighbouring nodes the robot can move to. Prior features: semantic utility and relevance. Relevant room: P(target | room type) > 0.

### Whole episodes with one input group zeroed, against the same policy with all inputs

| Input zeroed | Δ steps Full model (RTX 5070 run) [95% CI] | p | Δ SPL [95% CI] | Δ steps Full model (RTX 5070 run), seed 1 [95% CI] | p | Δ SPL [95% CI] |
|---|---|---|---|---|---|---|
| guidepost | +3.0 [+0.6, +5.9] | 0.081 | -0.037 [-0.066, -0.009] | +3.3 [+0.7, +6.8] | 0.068 | -0.031 [-0.057, -0.005] |
| teammates | +0.7 [-0.1, +1.5] | 0.375 | -0.003 [-0.027, +0.020] | -0.1 [-1.1, +0.9] | 0.907 | +0.018 [-0.010, +0.044] |
| frontiers | +59.9 [+49.1, +70.4] | <0.001 | -0.309 [-0.372, -0.246] | +54.0 [+43.9, +64.3] | <0.001 | -0.278 [-0.337, -0.216] |
| visited | +0.2 [-0.3, +0.7] | 1.000 | -0.006 [-0.018, +0.005] | +0.4 [0.0, +0.9] | 0.334 | -0.006 [-0.020, +0.006] |
| prior | -0.2 [-1.1, +0.5] | 1.000 | +0.003 [-0.020, +0.026] | - |  | - |
| prior + rooms | +1.7 [+0.3, +3.4] | 0.098 | -0.038 [-0.077, +0.001] | +1.5 [-0.5, +3.4] | 0.334 | -0.044 [-0.085, -0.002] |

4 robots, ideal channel, paired over the 100 test episodes; p Holm-corrected within each training. Positive steps: the policy needs that input. Prior and prior + rooms: the evaluations with --zero-features in results/.

## Figures

![diag_inputs](figures/diag_inputs.png)

Permutation importance of the policy inputs during the search (before the target is seen): share of decisions whose chosen node changes when one input group is shuffled across the nodes of the graph, when the room types are renamed (corridors kept), or when the target category is swapped; semantic features recomputed in the last two.

![diag_knockout](figures/diag_knockout.png)

Whole test episodes (4 robots) with one input group of the full model set to zero, paired with the same model with all inputs: mean difference per episode with 95% bootstrap interval. Right of zero in steps: the policy needs that input. Frontiers zeroed, off the scale: +60 steps / -0.31 SPL (Full model (RTX 5070 run)), +54 steps / -0.28 SPL (Full model (RTX 5070 run), seed 1).

![diag_gap](figures/diag_gap.png)

Decisions between the first view of a room that holds the target and the first view of the target (4 robots, 100 test episodes). The room label can only steer the search inside this gap.

