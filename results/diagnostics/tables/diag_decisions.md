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
