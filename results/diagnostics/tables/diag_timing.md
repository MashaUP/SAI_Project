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
