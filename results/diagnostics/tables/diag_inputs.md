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
