# Cooperative Semantic Object Search with Decentralized MARL

A team of drones with a constrained field-of-view camera has to find an object (for example a
fridge) in a large unknown building, as fast as possible. Every cell of the map has a room type and
may contain an object. Each robot builds **its own** map from its own sensor and from the messages of
its teammates, and runs **its own copy** of a shared policy that chooses the next viewpoint.

The project extends [MARVEL](https://github.com/marmotlab/MARVEL) (Chiun et al., ICRA 2025), a
graph-attention MARL planner for multi-robot exploration with constrained FoV, from pure exploration
to cooperative semantic search with an explicit decentralized communication layer.

Elective in AI project, DIAG, Sapienza University of Rome.
Authors: Andrea Masciarelli, Luca Zualdi.

![episode](docs/media/episode_semantic.gif)

*Semantic frontier baseline, 4 robots, target "tv" (test map 21). Left: ground truth (rooms by color, objects as
small squares, target as a star, area not yet seen by the team is shaded). Right: the local map of
robot 0, built only from its own sensor and from the messages of the other robots (squares are the
teammates' last communicated positions).*

## Contents

1. [What changes with respect to MARVEL](#what-changes-with-respect-to-marvel)
2. [How it works](#how-it-works)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Results so far](#results-so-far)
6. [Repository layout](#repository-layout)
7. [Roadmap and research questions](#roadmap-and-research-questions)
8. [Reading list](#reading-list)

## What changes with respect to MARVEL

| | MARVEL | This project |
|---|---|---|
| Task | explore the whole map | find (reach) one or more object categories |
| Map content | occupancy | occupancy + room type of every cell + objects |
| Robot knowledge | one shared map and one shared graph | one local map and one graph **per robot** |
| Information sharing | implicit (shared memory) | explicit messages: map deltas, poses, reached targets, intents |
| Channel | perfect | perfect by default; range limit, message drops and delays already implemented |
| Collision avoidance | central arbiter | every robot runs the same deterministic rule on the exchanged intents |
| Node features | 6 | 30: MARVEL's 6 + semantic utility, room relevance, goal flag, room one-hot, target one-hot, target known |
| Critic | ground-truth graph + other agents' actions | same + privileged semantics (true rooms, true goal nodes, path to the true goal) |
| Reward | frontiers seen, heading, completion | frontiers (down-weighted) + relevance-weighted novel area + target seen + target reached + progress to a known target |
| Replay memory | padded copies, about 0.5 MB per transition | compressed and unpadded, next state by reference, about 0.1 MB |

What is kept identical: maps, map resolution (0.4 m cells, 4 m node lattice), sensor model (FoV
sector with line of sight), motion model (1 m/s, 35 deg/s yaw), graph construction, the
information-driven action pruning (3 headings per neighbour), the network architecture and SAC with
centralized training and decentralized execution (CTDE).

## How it works

### Semantic layer

MARVEL maps are built from blocks of about 5 m: rooms are at least two blocks wide and are connected
by one-block-wide passages. A morphological opening wider than one block removes the passages; the
remaining connected components are rooms. Removed cells that touch a single room are merged into it
(alcoves), the others become corridors. Rooms get one of 7 types (corridor, living room, kitchen,
bedroom, bathroom, office, dining room) with a size bias (big rooms tend to be living or dining rooms,
small ones bathrooms) and a guaranteed minimum set of types. Then 13 object categories are placed
near the walls, each with probability P(object | room type) from a co-occurrence table
(`OBJECT_ROOM_PRIOR` in `semantic_marl/semantics.py`). Objects do not block motion (the robots are
drones flying at 2 m). Everything is generated on the fly from the episode seed, so the 4000 MARVEL
training maps give an unlimited number of different buildings.

![semantic maps](docs/media/semantic_maps.png)

### Sensor and task

The sensor is MARVEL's FoV sector (120 deg, 10 m, line of sight) but it now returns the observed cells
instead of writing into a shared map. For each observed cell the simulator returns occupancy, room
type and object label (ground truth in phase 1). The robot always observes the cell it stands on.

Every episode asks for one target category (configurable) that exists in the building, is reachable
and is not visible from the start. A node is a goal node if it is within 4 m of a target cell with
line of sight; the episode succeeds when a robot stands on a goal node (`SUCCESS_MODE = 'reach'`)
or, in the easier variant, as soon as the target is seen (`'see'`).

### One decentralized decision step

```
for every robot, in parallel:
 1. MAP round      broadcast the cells sensed since the last message (+ pose, reached targets);
                   fuse every received packet into the OWN local map
 2. GRAPH          refresh the OWN graph around the own pose and around each teammate's pose
 3. OBSERVATION    build node features from the OWN map and the teammates' last known poses
 4. DECISION       own copy of the policy -> (neighbour node, heading)
 5. INTENT round   broadcast the chosen node; all robots apply the same conflict rule
                   (shortest travel first, ties by id; a robot that loses its node takes the free graph neighbour
                   of its own node closest to it, ties by coordinates; none free: keeps the node)
 6. MOTION         fly to the node; the sensor fires 6 times on the way; packets go into the own map
```

The environment never gives a robot anything except its own sensor packets. All map sharing goes
through `CommChannel`, so with a lossy channel the local maps really diverge (the
`belief_divergence` metric measures by how much).

### Observation (per graph node)

| Feature | Meaning |
|---|---|
| dx, dy | node position relative to the robot (MARVEL) |
| utility | number of frontier points visible from the node (MARVEL) |
| guidepost | node on the shortest path to the closest known goal node, otherwise to the closest frontier node |
| occupancy | -1 own node, 1 node of a teammate (last communicated position) |
| best heading | heading that sees most frontiers from the node (MARVEL) |
| semantic utility | visible frontier points weighted by P(target \| room type of the frontier cell) |
| relevance | P(target \| room type of the node) |
| goal flag | a known target cell is within 4 m with line of sight |
| room one-hot (7) | room type of the node cell (always known: nodes live on observed free cells) |
| target one-hot (13) | categories still to be found (same for all nodes) |
| target known | at least one goal node is known (column 29) |
| frontier rooms (8), `--e2e` only | frontier cells observable from the node, counted per room type of the cell as the robot knows it (7 types, last column unknown), divided like utility |
| objects seen (13), `--e2e` only | 1 for every object category the robot has observed within 4 m (`OBJ_FEATURE_RADIUS`) of the node |

With `--e2e` (end-to-end semantics, `docs/end_to_end_semantics_plan.md`) the input has 51 columns instead of 30, the
two hand-written prior columns (semantic utility, relevance) are 0 and the network learns the room-object relations
from the raw columns above. The critic gets the same columns with ground truth: `objects seen` holds the objects
really in the room of every node.

Plus MARVEL's per-node frontier distribution and visited headings (36 bins each) and the candidate
headings of each neighbour. `USE_PRIOR_FEATURES` and `USE_ROOM_FEATURES` zero the semantic columns
for ablations without changing the network size. The prior could also come from a language model
(as in ESC or L3MVN) instead of the simulator table.

### Action

As in MARVEL: one of the neighbouring nodes on the 5x5 lattice neighbourhood times one of its 3 best
headings (pruned by information gain). The robot always has to move.

### Reward

| Term | Scope | Value |
|---|---|---|
| step penalty | team | -0.5 per decision step |
| MARVEL frontier and heading terms | individual + team | weight 0.5 |
| relevance-weighted novel free area | individual (cells first seen by this robot) | weight 1.0, normalized by the area of one FoV sector |
| same, over the cells newly seen by the team (each cell counted once) | team | weight 0.5 |
| target seen for the first time | team | +5 |
| target reached | team | +20 (episode ends when every target is reached) |
| progress towards a known target | individual | 0.5 per 4 m of ground-truth path shortened |

With `--e2e` each novel free cell is worth `w * relevance_with_unknown(room) + (1 - w) * NOVEL_CELL_CONSTANT`, where `w` falls
linearly from 1 to 0 over the first `--prior-anneal` episodes (default 4,000) and `NOVEL_CELL_CONSTANT` is the mean room-blind
weight over the 13 targets. Every transition stores the ingredients (prior-weighted area and cell count, individual and team), and
the reward is recomputed with the current `w` when a batch is sampled, so the critic never mixes weights.

Reward fixes for `--e2e` (all off by default; the defaults reproduce the reward of run `e2e5_a2k`): a policy whose prior weight
had fallen to 0 learned to walk away from a target it had already seen, because the dense exploration reward over the rest of
the house was worth more than the +20 that ends the episode. The fixes are

| flag | effect |
|---|---|
| `--target-reward R` | team reward for reaching a target (default 20; 50 makes ending the episode worth more than exploring on) |
| `--room-weight W` | extra `W * cells / S` for novel free cells in a ground-truth room that holds a remaining, still unseen target (individual, plus the team's unique cells at weight 0.5/1.0), reward only |
| `--explore-final X` | the weight of the MARVEL exploration terms falls from 0.5 to `X` together with the prior weight (default 0.5 = constant) |
| `--explore-off-when-known` | once every remaining target has been seen, exploration, coverage and room terms are 0: step penalty, seen/reached bonuses and progress remain |
| `--resume-from PATH` | start a new run (`--run-name`) from that checkpoint, same checks as `--resume`; the reward flags are not checked, changing the reward is the point |

The unweighted exploration terms are a sixth reward ingredient, so `Reward/explore_weight` in TensorBoard follows the schedule and
the buffer re-weights them at sampling time like the prior.

`--potential-shaping` (`--e2e` only, not with `--explore-off-when-known`) replaces the novel-area, room and team frontier terms by
potential-based shaping (Ng, Harada, Russell 1999): with `Phi` the running total of each term in the episode, the reward is
`F = gamma * Phi(s') - Phi(s)`, and `-Phi(s)` on the last step of a successful episode (`Phi(terminal) = 0`; a timeout is not
terminal). The discounted sum of `F` over an episode is 0, so these terms cannot change the optimal policy whatever their
weights, and the prior re-weighting at sampling stays exact (`F` is linear in the terms). What is left is not a potential: the step
penalty, seen/reached bonuses, progress, and MARVEL's individual term (it depends on the action) at weight
`W_EXPLORE_IND_POTENTIAL = 0.2`. That weight must stay below `-R_STEP / max(explore_reward) = 0.5 / 2 = 0.25`, so that no step has
a positive non-potential reward without real progress. The team frontier term keeps its place at `W_FRONTIER_POTENTIAL = 0.5`
(shaped). The flag is stored in the checkpoint and `--resume` refuses a mismatch. `--aux-weight W` adds an
auxiliary loss to the policy: a head on the node embeddings predicts which object categories are in each node's true room
(binary cross-entropy over the real nodes, ground truth used in training only; `Losses/aux_bce`, `Losses/aux_acc` in TensorBoard).

With `USE_PRIOR_FEATURES = False` (ablation E2) the novel-area terms ignore room types: every novel free cell gets the same weight, the average relevance over room types, so the reward keeps its scale but carries no semantic prior.

The ground-truth path length is only used in the reward, which is allowed under CTDE.

### Training

Discrete SAC as in MARVEL. The actor is the policy above. The critic (`TRAIN_ALGO = 3`) sees a
privileged graph: the robot's explored nodes followed by every unexplored ground-truth node, with
true room types, true goal nodes and a guidepost along the true shortest path to the goal, plus an
attention decoder over the other robots' current and chosen nodes for credit assignment. The
explored nodes come first, in the same order as in the actor's observation, so actor and critic
share node indices.

### Relation to the course

Lecture 12 (Gaussian-based active planning) presents the value of a view as a design choice:
discovery, coverage and objects are different "signals" on the same map and planner, and object
navigation is listed as a new signal. This project does the same on MARVEL's graph: frontier utility
is the discovery signal, and the semantic utility, relevance and goal flags are new signals fed to the
same policy. Merging the robots' maps assumes known poses, which is the multi-robot mapping problem of
Lecture 06 (SLAM) solved by construction in phase 1.

## Installation

Python 3.11 (3.13 also tested). **Install PyTorch first**, choosing the build for your GPU.
RTX 50xx cards (Blackwell, compute capability sm_120, e.g. the RTX 5070) need PyTorch 2.7 or newer
built with CUDA 12.8 or newer; older builds fail with "sm_120 is not compatible with the current
PyTorch installation".

```bash
conda create -n semmarl python=3.11 -y && conda activate semmarl
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU (RTX 50xx and older)
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

Or `conda env create -f environment.yml`. The MARVEL maps are already in `maps/` (4000 training, 100
test).

## Usage

```bash
# everything works: unit tests, baselines, tiny training, evaluation of its checkpoint
bash scripts/smoke_test.sh

# baselines on the 100 test maps
python evaluate.py --planners nearest semantic --n-agents 2 4 --n-maps 100

# training (set NUM_META_AGENT in config.py to about the number of CPU cores minus 2)
python train.py --run-name e1                         # E1, full model
python train.py --run-name e2a --no-prior             # E2a, no room/target prior features
python train.py --run-name e2b --no-prior --no-room   # E2b, also no room one-hot
python train.py --run-name e4 --train-algo 0          # E4, plain SAC critic
python train.py --run-name e2e --e2e --aux-weight 1 --prior-anneal 4000   # end-to-end semantics (see docs/)
python train.py --run-name e1_pc_s1 --seed 1          # second seed: name the run <run>_s1
tensorboard --logdir runs

# evaluate a checkpoint against the baselines and save a few GIFs
# (evaluate.py applies the ablation switches stored in the checkpoint, config.py is not edited)
python evaluate.py --planners policy semantic nearest --checkpoint runs/e1/model/checkpoint.pth --gifs 3

# the whole E1 / E3 / E5 / E6 table for one checkpoint: results/<tag>_<setting>.csv + results/<tag>_suite.md
python scripts/eval_suite.py --checkpoint runs/e1/model/checkpoint.pth --tag e1

# does this machine reproduce results/ episode by episode? (see "Reproducibility" below)
python scripts/check_platform.py

# every table and figure of the report from results/*.csv and runs/*/tb -> results/analysis/
python scripts/analyze.py
python scripts/analyze.py --budget 32   # the same with a 32-decision limit -> results/analysis_budget32/

# does the policy use the semantics? (test time only, see "Results")
python evaluate.py --planners policy semantic --checkpoint runs/e1_pc/model/checkpoint.pth --shuffle-rooms
python scripts/eval_suite.py --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc_zsem --zero-features prior room --planners policy --only ideal n2 n8

# why the semantics count so little (test time, see "Results"): files in results/diagnostics/
python scripts/diagnose_semantics.py timing --planners semantic utility nearest semantic@1
python scripts/diagnose_semantics.py inputs --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc
python scripts/diagnose_semantics.py knockout --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc --groups frontiers guidepost
python scripts/diagnose_semantics.py report

# phase 2 style tests: lossy channel, limited range, delays, noisy semantics
python evaluate.py --planners semantic --comm-drop 0.5 --comm-delay 2
python evaluate.py --planners semantic --comm-range 20
python evaluate.py --planners semantic --room-noise 0.25 --obj-fn 0.25 --obj-fp 0.005
```

Useful `train.py` flags: `--workers 0` (no Ray, everything in one process), `--smoke`, `--n-agents`,
`--targets`, `--comm-drop`, `--comm-delay`, `--comm-range`, `--room-noise`, `--obj-fn`, `--obj-fp`,
`--no-fusion`, `--no-prior`, `--no-room`, `--train-algo`, `--resume`, `--run-name`, `--batch-size`,
`--gpu-mem-fraction` (cap on PyTorch's GPU memory: on an 8 GB GPU under Windows use `--batch-size 128
--gpu-mem-fraction 0.85`, otherwise the driver spills into system RAM and training gets ten times slower), `--seed`.
The seed changes everything random in training: network initialization, action and replay sampling, the order of
the 4000 training maps and the buildings, targets and start poses generated on them (episode seed = episode number
+ 1,000,000 x seed). Seed 0 keeps the sequence of the runs in `results/`. A checkpoint stores its ablation
switches, critic type and seed; `--resume` refuses to continue it with different ones.
`evaluate.py` writes one row per episode to a CSV plus a markdown summary.

Metrics: success rate, SPL (success weighted by the ratio between the shortest start-to-goal path
of the best placed robot and the path of the robot that reached the target), decision steps,
makespan (longest path among the robots), step of first detection, explored fraction, belief
divergence (average fraction of the team's knowledge that a robot is missing) and communication
volume.

## Results so far

All numbers: 100 MARVEL test maps, same building, target and start poses for every planner, 120 deg
FoV, 10 m range, 4 robots and ideal channel unless stated, measured on the x86-64 Linux reference
platform (see [Reproducibility](#reproducibility)). The tables of this section come from
`python scripts/analyze.py`; the complete set is in
[`results/analysis/summary.md`](results/analysis/summary.md). Differences between two planners are
paired per episode: mean difference with a 95% bootstrap interval and a sign-flip permutation p-value,
Holm-corrected within each family of comparisons. All policies were trained with 4 robots, an ideal
channel and noise-free semantics, so every other setting is zero-shot. Every configuration trained on
the RTX 5070 also has a second training seed (`<run>_s1`): the tables below show the first seed, and
[Second training seed](#second-training-seed) checks which conclusions hold for both.

### Training runs

| Run | Experiment | Hardware | Episodes | Hours | Success / SPL / steps, last 512 training episodes |
|---|---|---|---|---|---|
| `e1` | E1, full model | Colab T4, batch 256, 2 workers | 4,004 | 9.8 | 1.00 / 0.591 / 12.2 |
| `e1_pc` | E1, full model (replicate) | RTX 5070 Laptop, batch 128, 4 workers | 4,000 | 4.8 (first session slowed by GPU memory) | 1.00 / 0.577 / 12.4 |
| `e2a` | E2a, `--no-prior` | RTX 5070 Laptop, batch 128, 4 workers | 4,000 | 2.4 | 1.00 / 0.584 / 12.3 |
| `e2b` | E2b, `--no-prior --no-room` | RTX 5070 Laptop, batch 128, 4 workers | 4,000 | 2.3 | 1.00 / 0.603 / 11.7 |
| `e4` | E4, `--train-algo 0` (plain SAC critic) | RTX 5070 Laptop, batch 128, 4 workers | 4,000 | 1.5 | 1.00 / 0.620 / 11.7 |
| `e1_pc_s1` | E1, second seed (`--seed 1`) | RTX 5070 Laptop, batch 128, 8 workers | 4,000 | 2.3 | 1.00 / 0.587 / 12.5 |
| `e2a_s1` | E2a, second seed | RTX 5070 Laptop, batch 128, 8 workers | 4,000 | 2.3 | 1.00 / 0.594 / 12.5 |
| `e2b_s1` | E2b, second seed | RTX 5070 Laptop, batch 128, 8 workers | 4,000 | 2.3 | 1.00 / 0.575 / 12.9 |
| `e4_s1` | E4, second seed | RTX 5070 Laptop, batch 128, 8 workers | 4,000 | 1.5 | 1.00 / 0.624 / 12.0 |

`e1_pc` repeats E1 on the same machine and with the same batch size as the ablations, which are
compared with it; the Colab run gives a second full-model training. The `_s1` runs train every
configuration again with `--seed 1`: other network initialization, action and replay sampling, and
other training buildings. Workers are the parallel processes that play the training episodes: the
second seeds used 8 instead of 4, with the same 4000 episodes and 4 updates per episode; only the
delay between the learner and the collected episodes changes, and the training curves end at the
same level ([`training_seeds.png`](results/analysis/figures/training_seeds.png)).

![training curves](results/analysis/figures/training_curves.png)

### Learned policy against the semantic frontier (E1, E3, E5, E6)

Success / SPL / decision steps, then the paired difference in steps, policy - semantic frontier
(negative = the policy finds the target sooner), for the two trainings of the full model.

| setting | semantic frontier | full model, RTX 5070 | Δ steps [95% CI], p | full model, Colab | Δ steps [95% CI], p |
|---|---|---|---|---|---|
| E1, 4 robots | 1.00 / 0.557 / 18.1 | 1.00 / 0.575 / 14.7 | -3.4 [-5.2, -1.6], 0.005 | 1.00 / 0.592 / 14.9 | -3.1 [-5.2, -1.2], 0.041 |
| E3, 2 robots | 1.00 / 0.521 / 22.5 | 0.99 / 0.517 / 22.5 | 0.0 [-3.3, +3.7], 1.000 | 1.00 / 0.522 / 21.0 | -1.5 [-4.4, +1.4], 1.000 |
| E3, 8 robots | 1.00 / 0.575 / 16.6 | 1.00 / 0.619 / 11.9 | -4.7 [-6.3, -3.3], 0.002 | 1.00 / 0.641 / 11.6 | -5.1 [-6.7, -3.7], 0.002 |
| E5, 20 m range | 1.00 / 0.586 / 16.6 | 1.00 / 0.574 / 15.3 | -1.3 [-3.1, +0.5], 1.000 | 1.00 / 0.591 / 15.5 | -1.1 [-2.9, +0.9], 1.000 |
| E5, 50% drops, 2-step delay | 1.00 / 0.518 / 20.8 | 1.00 / 0.511 / 19.6 | -1.2 [-3.4, +1.1], 1.000 | 1.00 / 0.541 / 17.7 | -3.1 [-5.4, -1.0], 0.138 |
| E6a, noisy semantics + fusion | 1.00 / 0.517 / 20.5 | 1.00 / 0.521 / 16.6 | -3.9 [-6.0, -1.9], 0.009 | 1.00 / 0.555 / 15.3 | -5.2 [-7.3, -3.2], 0.002 |
| E6b, noisy semantics, no fusion | 0.85 / 0.291 / 45.5 | 0.98 / 0.395 / 26.6 | -19.0 [-25.3, -13.1], 0.002 | 0.98 / 0.389 / 27.2 | -18.3 [-24.9, -12.1], 0.002 |
| E5 + E6, drops + delay + noise + fusion | 1.00 / 0.497 / 21.4 | 1.00 / 0.500 / 18.8 | -2.6 [-4.8, -0.5], 0.393 | 1.00 / 0.479 / 20.9 | -0.4 [-3.3, +2.6], 1.000 |

![robustness](results/analysis/figures/robustness.png)

- Where it was trained, the full model needs about 3 fewer decisions than the semantic frontier
  baseline (14.7 against 18.1, about 19% less), and the two trainings agree (-3.4 and -3.1).
- Team size: the gain grows with 8 robots (-4.7 and -5.1) and disappears with 2. The policy seems
  to have learned mostly how to spread a team, which matters more when the team is large.
- Noise: with noisy labels and fusion the policy stays ahead (-3.9 and -5.2). Without fusion the
  baseline fails 15% of the episodes and the policy needs 19 fewer decisions.
- Communication: with a 20 m range or with 50% drops and a 2-step delay the gain shrinks and is no
  longer significant. On the drops setting the two trainings differ by 2 steps (-1.2 and -3.1), a
  first measure of run-to-run variance.
- SPL improves much less than steps (+0.018 in the training setting, not significant): the gain is in
  the time the team needs to find the target, not in the path of the robot that reaches it.

### Ablations (E2a, E2b, E4)

Paired difference in decision steps, ablation - full model (RTX 5070 run), 95% interval and
Holm-corrected p; negative = the ablation is faster. The table shows five of the eight settings; all
of them, with SPL, are in [`results/analysis/tables/ablations.md`](results/analysis/tables/ablations.md).

| setting | no prior (E2a) | no prior, no rooms (E2b) | plain SAC critic (E4) |
|---|---|---|---|
| ideal, 4 robots | +0.7 [-0.7, +2.3], 1.000 | +0.5 [-0.8, +1.8], 1.000 | -0.2 [-1.7, +1.3], 1.000 |
| 2 robots | -2.6 [-6.4, +0.5], 1.000 | -3.1 [-6.8, 0.0], 1.000 | -1.6 [-5.5, +2.0], 1.000 |
| 8 robots | -0.1 [-0.7, +0.3], 1.000 | -0.2 [-0.7, +0.4], 1.000 | -0.5 [-1.0, 0.0], 1.000 |
| noisy semantics, no fusion | +1.1 [-3.4, +5.5], 1.000 | +8.8 [+4.0, +14.1], 0.018 | -1.8 [-6.3, +3.1], 1.000 |
| drops + delay + noise | +3.0 [+1.1, +4.9], 0.056 | +2.6 [+0.6, +4.9], 0.336 | +1.5 [-0.5, +3.8], 1.000 |

![ablations](results/analysis/figures/ablation_paired_main.png)

- **Semantics.** With perfect perception, removing the prior (E2a), or the prior and the room labels
  (E2b), changes nothing measurable, and both ablations still beat the semantic frontier baseline by
  about 3 steps. Most of the policy's gain therefore comes from learned coordination, not from the
  semantic features. Semantics starts to matter when perception degrades: without fusion the model
  without room labels needs 8.8 more decisions and succeeds in 93% of the episodes (98% for the full
  model); with drops, delay and noise together the model without the prior needs 3.0 more
  (p = 0.056).
- **Critic.** The plain SAC critic (no privileged information, no attention over the other robots)
  needs as many steps as the full model and reaches a higher SPL in several settings, significant
  with 8 robots (+0.042, p = 0.020) and with noisy semantics (+0.077 and +0.088, p = 0.001 and
  0.005). It also trains faster (1.5 h against 2.3-2.4 h). In this setting the privileged and
  attentive critic of MARVEL brings no benefit.
- **Second seed.** The tests above measure the variability across test episodes, not across
  trainings. With a second training of every configuration, the differences of E2a and E2b from the
  full model in the training setting change sign, and the E2a effect with drops, delay and noise does
  not come back; the E2b effect without fusion and the higher SPL of E4 do. See
  [Second training seed](#second-training-seed).

### Does the policy use the semantics? (test-time checks)

Two interventions at test time, suggested by the supervisor, on models trained with the semantic
features. **Zeroing**: the full model is evaluated with the prior columns (relevance, semantic
utility), or the prior and the room one-hot, set to zero. **Shuffling**: every non-corridor room
type is replaced by another one (a random derangement per episode, e.g. every kitchen is labelled
bathroom), so objects are no longer in the rooms the prior expects. Building, objects, target and
start poses do not change, so both checks are paired with the normal episodes of the same planner.
Paired difference in decision steps, after - before (positive = the change hurts):

| planner | change at test time | 4 robots | 2 robots |
|---|---|---|---|
| full model (RTX 5070) | prior zeroed | -0.2 [-1.1, +0.5] | -1.4 [-4.2, +0.4] |
| full model (RTX 5070) | prior and rooms zeroed | +1.7 [+0.3, +3.4] | -0.2 [-4.0, +3.0] |
| full model (RTX 5070) | room labels shuffled | +1.5 [-0.4, +4.0] | +4.8 [-0.4, +9.8] |
| full model (Colab) | room labels shuffled | +1.5 [-0.5, +4.1] | -0.2 [-3.0, +2.6] |
| no prior (E2a) | room labels shuffled | 0.0 [-1.3, +1.5] | +3.2 [+0.6, +6.2] |
| no prior, no rooms (E2b) | room labels shuffled | 0.0 (identical episodes) | 0.0 (identical episodes) |
| plain SAC critic (E4) | room labels shuffled | +0.5 [-0.4, +1.3] | -1.2 [-3.7, +1.1] |
| semantic frontier | room labels shuffled | +2.1 [+0.7, +3.7] | +3.2 [+0.6, +6.1] |

With SPL and Holm-corrected p-values in [`results/analysis/tables/semantics_check.md`](results/analysis/tables/semantics_check.md);
figure [`semantics_check.png`](results/analysis/figures/semantics_check.png).

- The check works: the semantic frontier baseline, which follows the prior, gets slower with shuffled
  labels (SPL -0.045, p = 0.043 after correction), and E2b, which never sees room labels, gives
  exactly the same episodes (a useful sanity check of the decentralized pipeline).
- The full model ignores the prior: zeroing it changes nothing with 2, 4 or 8 robots.
- It uses the room labels a little: zeroing them costs 1.7 steps with 4 robots, and with 2 robots
  wrong labels cost 4.8 steps and 0.054 SPL. With shuffled labels and 2 robots the full model becomes
  clearly worse than E2b (8.0 more steps, p = 0.007), which is not misled because it has no labels.
  None of the effects of the full model is significant after correcting for the 18 comparisons.
- The reliance differs between trainings: the Colab run of the full model and E4 are not clearly
  hurt by wrong labels. The second seed of the full model is hurt again, in the same direction (next
  section).

### Second training seed

Every configuration trained on the RTX 5070 was trained again with `--seed 1` (other network
initialization, sampling and training buildings) and evaluated in every setting. Seed k of one
configuration is compared with seed k of the other on the same test episodes. The pooled difference
averages the per-episode difference over the two seeds (95% bootstrap interval over the test
episodes, Holm-corrected p within each family). Two seeds cannot measure the training variance by
themselves, so the question is whether the two seeds agree. Paired difference in decision steps:

| comparison | setting | seed 0 | seed 1 | pooled [95% CI], p |
|---|---|---|---|---|
| full model - semantic frontier | 4 robots | -3.4 | -2.7 | -3.1 [-4.6, -1.6], 0.002 |
| full model - semantic frontier | 2 robots | 0.0 | -1.7 | -0.9 [-3.3, +1.7], 1.000 |
| full model - semantic frontier | 8 robots | -4.7 | -4.7 | -4.7 [-6.3, -3.3], 0.002 |
| full model - semantic frontier | noisy semantics, no fusion | -19.0 | -16.6 | -17.8 [-23.1, -13.0], 0.002 |
| no prior (E2a) - full model | 4 robots | +0.7 | -1.7 | -0.5 [-1.6, +0.7], 1.000 |
| no prior, no rooms (E2b) - full model | 4 robots | +0.5 | -1.9 | -0.7 [-1.8, +0.3], 1.000 |
| plain SAC critic (E4) - full model | 4 robots | -0.2 | -1.0 | -0.6 [-1.8, +0.6], 1.000 |
| no prior (E2a) - full model | drops + delay + noise | +3.0 | -0.4 | +1.3 [-0.1, +2.8], 1.000 |
| no prior, no rooms (E2b) - full model | noisy semantics, no fusion | +8.8 | +6.0 | +7.4 [+4.0, +11.0], 0.001 |
| full model, prior and rooms zeroed | 4 robots | +1.7 | +1.5 | +1.6 [+0.3, +3.0], 0.181 |
| full model, prior and rooms zeroed | 2 robots | -0.2 | +4.3 | +2.1 [-0.6, +4.6], 1.000 |
| full model, room labels shuffled | 4 robots | +1.5 | +1.4 | +1.5 [+0.1, +3.0], 0.377 |
| full model, room labels shuffled | 2 robots | +4.8 | +2.9 | +3.9 [+0.9, +7.1], 0.172 |
| no prior (E2a), room labels shuffled | 2 robots | +3.2 | -2.0 | +0.6 [-1.2, +2.4], 1.000 |

Every setting, with intervals for each seed and SPL, is in `results/analysis/tables/seeds_*.md`;
figures [`seeds_ablation.png`](results/analysis/figures/seeds_ablation.png),
[`seeds_policy_vs_semantic.png`](results/analysis/figures/seeds_policy_vs_semantic.png) and
[`seeds_semantics.png`](results/analysis/figures/seeds_semantics.png).

![second seed, semantics checks](results/analysis/figures/seeds_semantics.png)

- **The main result holds.** Both seeds of every configuration beat the semantic frontier in the
  training setting and with 8 robots by similar margins, and all of them keep the large gain with
  noisy semantics without fusion. With 2 robots neither seed of the full model gains clearly.
- **Run-to-run variance is as large as the ablation effects.** In the training setting the second
  seed of the full model is a little slower (15.3 against 14.7 steps) and the second seeds of the
  ablations a little faster, so the effects of E2a and E2b change sign between the seeds. Pooled, no
  ablation differs significantly from the full model in steps with 2, 4 or 8 robots: with perfect
  perception the semantic features bring no measurable gain.
- **What replicates.** Without fusion of noisy semantics the model without prior and room labels
  (E2b) needs more steps than the full model in both seeds (+8.8 and +6.0, pooled +7.4, p = 0.001):
  semantics help when object detections are unreliable. The plain SAC critic (E4) reaches a higher
  SPL with the same number of steps in both seeds (pooled +0.062 with 4 robots and +0.053 with 8,
  p = 0.001), so the privileged and attentive critic brings no benefit here.
- **Semantics checks.** Both seeds of the full model get slower with shuffled room labels (+1.5 and
  +1.4 steps with 4 robots, +4.8 and +2.9 with 2) and, with 4 robots, with the prior and the rooms
  zeroed (+1.7 and +1.5). The direction is consistent but the effect is small: after correcting for
  the 11 pooled checks only the SPL loss of the zeroed model with 2 robots is significant (-0.064,
  p = 0.006; -0.087, p = 0.002 with a 32-decision limit). The full model uses the room labels a
  little; the effect of shuffled labels on E2a with 2 robots does not replicate, and E4 is not hurt
  by wrong labels in either seed.

### Tighter step limit

With a 128-decision limit almost every episode succeeds, so only the number of steps separates the
planners. The policy has no notion of time, so stopping an episode after L decisions changes nothing
before L: an episode succeeds within L if and only if it succeeded in at most L steps (checked against
a real evaluation with `--max-steps 32`, 100 of 100 episodes identical). `analyze.py` reports the
success rate for several limits, and `python scripts/analyze.py --budget 32` redoes every table and
figure with a 32-decision limit in [`results/analysis_budget32/`](results/analysis_budget32/summary.md).

| success within L decisions, 4 robots | 16 | 24 | 32 | 48 | 128 |
|---|---|---|---|---|---|
| full model (RTX 5070) | 69% | 83% | 93% | 98% | 100% |
| plain SAC critic (E4) | 70% | 82% | 91% | 98% | 100% |
| no prior, no rooms (E2b) | 64% | 82% | 89% | 100% | 100% |
| semantic frontier | 59% | 78% | 87% | 90% | 100% |
| nearest frontier | 53% | 70% | 79% | 92% | 100% |

With a 32-decision limit (full model against the semantic frontier, success and paired steps):

| setting | full model | semantic frontier | Δ steps [95% CI], p |
|---|---|---|---|
| ideal, 4 robots | 93% | 87% | -1.8 [-2.9, -0.6], 0.066 |
| 2 robots | 80% | 77% | -0.5 [-1.9, +1.0], 1.000 |
| 8 robots | 97% | 86% | -3.1 [-4.1, -2.2], 0.002 |
| noisy semantics, no fusion | 73% | 55% | -3.8 [-5.2, -2.5], 0.002 |
| shuffled room labels, 4 robots | 89% | 84% | -2.2 [-3.4, -0.9], 0.021 |

Part of the gain measured with 128 decisions came from a few episodes in which the baseline searches
for a very long time: with a 32 limit the advantage in the training setting shrinks (-1.8 steps, not
significant after correcting for 50 comparisons), while it stays clear with 8 robots and with noisy
perception, where the success rate now shows it too (+11 and +18 points). The second seed of the
full model solves 88% of the episodes within 32 decisions (93% for the first seed, 87% for the
baseline); pooled over both seeds the gain over the baseline is -1.5 steps [-2.5, -0.6] with 4 robots
(p = 0.033) and -3.2 [-4.1, -2.3] with 8 (p = 0.002).

### Why the policy uses the semantics so little

The checks above show that, with perfect perception, the policy gains little from the semantics. On
18 December the supervisor asked to find out why, by switching the components of the system on and
off. `scripts/diagnose_semantics.py` does it at test time on the trained models (4 robots, ideal
channel, the same 100 test episodes); every table is in
[`results/diagnostics/report.md`](results/diagnostics/report.md). In short: in these buildings the
semantics can only help in the last decisions of a search, so even a planner built on the prior gains
nothing from it, and the reward gives the policy no reason to care.

1. **The prior is worth nothing even to a planner built on it.** The `utility` planner is the
   semantic frontier with the prior switched off. It is as fast as the semantic frontier with 2, 4
   and 8 robots (semantic - utility: +0.5 [-1.2, +2.1], +0.6 [-0.4, +1.8] and +0.5 [-0.7, +1.6]
   steps). No weighting of the prior helps: with every frontier cell counting P(target | room type) + w,
   w from 0.1 to 3 gives between -0.3 and +0.6 steps, none significant. With a 5 m sensor range, where
   rooms are seen only in part and the label arrives earlier, a strong prior even tends to hurt (+2.3
   [+0.6, +4.0] steps with the default weight, +1.6 [+0.5, +2.7] with w = 0.3; p = 0.06 and 0.05
   after correction).
   *Follow-up (19 December, preliminary, macOS, not yet in `results/`):* part of this is how the prior
   was used. The semantic frontier gives corridor and unknown frontier cells a weight of 0, the same as
   a room of the wrong type, so it never prefers leaving a living room for the unknown when it looks
   for a toilet. The `expected` planner (`--planners expected`) gives them the prior expected in an
   unseen room instead. With one target category per run (100 episodes each, 4 robots): at 10 m it
   ties with `utility` for all 13 categories; at 5 m it needs fewer steps for 10 of 13, clearly for
   toilet (-3.0 [-4.6, -1.5] of 35) and sink (-1.2 [-2.4, 0.0] of 19), while the old semantic frontier
   is slower than `utility` for 8 of 13. To be re-run on the reference platform before it is reported.
2. **The semantics act only at the end of a search.** Room types are drawn from the room size alone
   (`assign_room_types`), with no rule on which room is next to which, so a label says nothing about
   the rooms not seen yet: the prior can only point inside a room already in view. The full model
   first sees a room that holds the target after 10.8 of its 14.7 decisions, and the target itself 2
   decisions later (median; within one decision in 40% of the episodes), because the 10 m camera sees
   most of a room at once. A target category also has 3.5 instances in 3.5 rooms per building, so
   plain exploration soon meets one.
3. **The reward does not tell semantic search from coverage.** Per robot and episode the two
   relevance-weighted area terms are worth +1.6, against +20 for reaching the target, +5 for seeing
   it, -7.3 of step penalty and +12.8 of exploration terms. Along the paths actually driven, weighting
   the new area by the prior or by the room-blind mean relevance (as in the no-prior ablation) gives
   the same reward (-0.01 per episode), so the critic cannot reward a semantic search.
4. **The policy reacts to the room labels no more than to anything else.** At every decision of the
   greedy policy (same episodes as `evaluate.py`) one input is changed and we count how often the
   chosen node changes during the search, before the target is seen. Most decisions are close calls:
   the action taken has 37% of the probability on average, among about 12 neighbouring nodes, so any
   change flips some of them. Even E2b, which has no room labels and for which the target category
   says nothing about the nodes, changes 18% of its choices when asked for another target. Renaming
   the room types for the full model (every kitchen read as, say, a bathroom; corridors kept, prior
   recomputed) changes 20% of its choices (19% for the second seed), about the same; shuffling the
   explicit prior features 6%. Only the frontier information stands out (83%, 80% and 87% when
   shuffled across the nodes), and the room input moved across the nodes (37%), which also moves the
   corridors. Over whole episodes wrong labels cost 1.5 steps and zeroing the prior nothing.
5. **Which components count.** Whole episodes with one input group set to zero, paired with the same
   model with all inputs (difference in decision steps with 95% interval; p-values and SPL in the
   report):

| input group zeroed | full model, seed 0 | full model, seed 1 |
|---|---|---|
| frontier utility and directions | +59.9 [+49.1, +70.4] | +54.0 [+43.9, +64.3] |
| guidepost (path to the nearest frontier or goal) | +3.0 [+0.6, +5.9] | +3.3 [+0.7, +6.8] |
| prior and room labels | +1.7 [+0.3, +3.4] | +1.5 [-0.5, +3.4] |
| teammate positions | +0.7 [-0.1, +1.5] | -0.1 [-1.1, +0.9] |
| headings already observed | +0.2 [-0.3, +0.7] | +0.4 [0.0, +0.9] |
| prior | -0.2 [-1.1, +0.5] | not run |

Without frontier information the policy wanders (success within 128 decisions falls to 44% and 49%).
The guidepost (MARVEL's path to the nearest frontier) is worth 3 steps (p = 0.08 and 0.07 after
correction, SPL -0.037 and -0.031), the semantics about 1.5, and the positions of the teammates and
the headings already observed nothing measurable; what matters about the teammates probably reaches
each robot through the shared map, where the frontiers they explore disappear.

![input groups switched off](results/diagnostics/figures/diag_knockout.png)

**What we conclude.** The semantic part works as intended (the semantic heuristic is hurt by wrong
labels, E2b gives identical episodes with shuffled labels) and the policy uses it, but this simulator
gives it little to work with: semantics pay off only when a room label predicts something about what
has not been seen yet. With perfect perception they are worth about 1.5 steps out of 15 (wrong or
zeroed labels, both seeds), the size of the run-to-run variation: the ablation effects change sign
between the two seeds, which is why the ablations cannot separate them.
Where perception is imperfect they already matter: without fusion of noisy detections, the model
trained without prior and room labels (E2b) needs 7.4 more steps (both seeds, p = 0.001).

The intervention the diagnostics point to is in the environment, not in the policy or the reward: a
building generator in which room types follow a spatial layout (kitchen next to dining room, bathrooms
next to bedrooms), with a prior over neighbouring rooms. It changes the task, so we leave it as future
work. The cheaper options are ruled out by point 1: a shorter sensor range or a team of 2 robots (the
prior does not help a hand-made planner there either), or a larger weight on the semantic reward
(along the paths driven it equals the plain area reward). So we did not retrain.

### Heuristic baselines

| planner | robots | channel | success | SPL | steps | makespan (m) | first seen (step) |
|---|---|---|---|---|---|---|---|
| nearest frontier | 2 | ideal | 1.00 | 0.471 | 31.6 ± 26.9 | 152.5 ± 126.9 | 30.7 ± 27.0 |
| semantic frontier | 2 | ideal | 1.00 | 0.521 | 22.5 ± 18.5 | 136.9 ± 114.1 | 21.7 ± 18.6 |
| utility frontier (no prior) | 2 | ideal | 1.00 | 0.535 | 22.0 ± 19.2 | 132.1 ± 116.3 | 21.1 ± 19.3 |
| nearest frontier | 4 | ideal | 1.00 | 0.543 | 20.2 ± 16.0 | 118.8 ± 94.9 | 18.9 ± 16.0 |
| semantic frontier | 4 | ideal | 1.00 | 0.557 | 18.1 ± 15.1 | 119.6 ± 100.1 | 17.1 ± 15.2 |
| utility frontier (no prior) | 4 | ideal | 1.00 | 0.562 | 17.5 ± 14.4 | 114.8 ± 96.5 | 16.5 ± 14.4 |
| semantic frontier | 4 | 50% drops, 2-step delay | 1.00 | 0.518 | 20.8 ± 17.5 | 128.3 ± 109.9 | 20.0 ± 17.8 |
| semantic frontier | 4 | 20 m range | 1.00 | 0.586 | 16.6 ± 13.3 | 107.9 ± 86.0 | 15.7 ± 13.4 |
| nearest frontier, no claims | 4 | ideal | 1.00 | 0.506 | 24.2 ± 18.6 | 124.7 ± 95.6 | 23.2 ± 18.6 |
| semantic frontier, no claims | 4 | ideal | 1.00 | 0.561 | 20.7 ± 18.8 | 125.2 ± 113.9 | 19.7 ± 18.8 |

- The semantic frontier needs fewer steps than the nearest frontier: 9.0 ± 1.6 with two robots
  (better in 75% of the episodes) and 2.1 ± 0.8 with four (better in 56%, worse in 31%). This gain
  does not come from the prior. The utility frontier (`--planners utility`, added on 18 December) is
  the same planner with the prior switched off, and it is as fast: semantic - utility is +0.5 steps
  [-1.2, +2.1] with two robots and +0.6 [-0.4, +1.8] with four, not significant. What helps is
  ranking frontiers by the unknown area they reveal per meter of path (see "Why the policy uses the
  semantics so little").
- Communication: 50% message drops and a 2-step delay cost the semantic planner 2.7 ± 1.0 steps. A
  20 m range limit makes it slightly faster (1.5 ± 0.6 fewer steps), consistent with the next point:
  fewer claims received means fewer detours.
- The coordination rule (a robot avoids frontiers within 10 m of the goal claimed by a lower-id
  teammate) saves 4.0 ± 0.7 steps for the nearest-frontier planner (helps in 66% of the episodes),
  but is not consistent for the semantic one: 2.6 ± 1.4 steps on average, helping in 38% of the
  episodes and hurting in 44%. Deciding who goes to which promising room is exactly where a learned
  decentralized policy can do better than a hand-written rule.

### Reproducibility

Episodes are deterministic on one platform, but not across platforms. The same commit gives the
same episodes on this machine and on Colab (x86-64 Linux, Xeon with AVX-512), but different
episodes on macOS (ARM): only 37 of 100 semantic-baseline episodes were identical. Tiny
floating-point differences (ray rounding, ties between scores) change one decision and then the
rest of the episode. Means move by about one step, so the conclusions hold, but numbers from
different platforms must not be compared or mixed in one table. Everything in `results/` comes from
the reference platform; `python scripts/check_platform.py` tells in 15 seconds whether a machine gives
the same episodes. Numbers in this README before 10 December were measured on macOS and are
superseded.

Per-episode results are in `results/` (CSV files, markdown summaries, `<run>_suite.md`). The Windows
PC used for the `e1_pc`, `e2a`, `e2b` and `e4` runs passes `check_platform.py` and reproduced the
Linux episodes exactly (100 of 100, policy and baseline).

## Repository layout

```
config.py                  all parameters
train.py                   SAC training (CTDE), Ray workers or in-process
evaluate.py                evaluation of policy / baselines, CSV + markdown summary, GIFs
semantic_marl/
  semantics.py             room segmentation, room types, objects, co-occurrence prior
  sensor.py                FoV raycaster
  env.py                   ground truth, task, ground-truth graph, team map (metrics only)
  belief.py                observation packets and per-robot local map
  comm.py                  messages, channel model, decentralized conflict resolution
  node_manager.py          per-robot exploration graph (from MARVEL)
  agent.py                 decentralized agent and observation (feature layout in COL)
  privileged.py            critic observation with ground truth
  planners.py              policy wrapper and heuristic baselines
  rollout.py               episode loop, rewards, metrics, training transitions
  buffer.py                compression, batching, replay buffer
  model.py                 MARVEL policy and critic networks
  motion.py, utils.py, plotting.py
maps/train, maps/test      MARVEL maps
scripts/                   eval_suite.py (all report settings), analyze.py (report tables and figures),
                           diagnose_semantics.py (why the semantics count little), check_platform.py,
                           colab_train.ipynb, bench_update.py, smoke test, semantic map rendering
tests/                     unit tests
results/                   evaluation CSVs and summaries (reference platform, see results/README.md);
                           results/analysis/ holds the report tables (Markdown, LaTeX) and figures,
                           results/diagnostics/ the diagnostics of the use of semantics
runs/                      checkpoints, TensorBoard logs, GIFs (git-ignored), e.g. runs/e1
```

## Roadmap and research questions

Phase 1 (ground truth, synchronized):
- [x] semantic simulator, decentralized pipeline, baselines, training pipeline
- [x] train the policy on the GPU and compare with the baselines
- [x] ablations: E2a `--no-prior`, E2b `--no-prior --no-room`, E4 `--train-algo 0` (about 4,000 episodes each, like E1)
- [x] generalization to other team sizes (train with 4, test with 2 and 8)
- [x] a second training seed for every configuration (`--seed 1`), to separate real effects from run-to-run variance
- [x] test-time feature ablation: the full model evaluated with prior and room columns zeroed, without retraining
- [x] shuffled room labels at test time, for every model and the semantic baseline
- [x] success rate for tighter step limits (exact, from the same evaluations)
- [x] why the policy uses the semantics so little: test-time diagnostics (`scripts/diagnose_semantics.py`)
- [ ] a setting where semantics matter with perfect perception: not 2 robots or a 5 m sensor range (the
  prior does not help a hand-made planner there either), but buildings whose room types follow a spatial
  layout (a label then says something about the rooms not seen yet)
- [ ] generalization to other FoV / sensor range

Phase 2 (optional):
- [x] noisy semantics (wrong room or object labels) with a proper fusion rule in `LocalBelief.fuse`
- [ ] lossy, delayed and range-limited communication during training, not only at test time
- [ ] asynchronous decisions (robots replan when they arrive, not all together)
- [ ] learn what to communicate (TarMAC-style attention) instead of sending every new cell

Questions worth answering in the report: does the learned policy split the team between promising
rooms better than claims on frontiers do? How much of the gain comes from the prior versus the
room labels (answer with two seeds: nothing measurable with perfect perception, more when
perception is noisy and not fused)? How does
performance degrade with the channel (the gain shrinks), and does training under a bad channel help?

## Reading list

Base:
- J. Chiun et al., MARVEL: Multi-Agent Reinforcement Learning for constrained field-of-View
  multi-robot Exploration in Large-scale environments, ICRA 2025. [arXiv](https://arxiv.org/abs/2502.20217)
- Y. Cao et al., Deep reinforcement learning-based large-scale robot exploration, RA-L 2024 (the
  graph-attention exploration network MARVEL builds on).
- S. Iqbal, F. Sha, Actor-Attention-Critic for Multi-Agent Reinforcement Learning, ICML 2019 (the
  attentive critic).
- P. Christodoulou, Soft Actor-Critic for Discrete Action Settings, 2019.

Semantic object navigation (where the semantic features come from):
- D. S. Chaplot et al., Object Goal Navigation using Goal-Oriented Semantic Exploration, NeurIPS 2020.
- S. K. Ramakrishnan et al., PONI: Potential Functions for ObjectGoal Navigation with
  Interaction-free Learning, CVPR 2022 (scoring frontiers by where the object is likely to be).
- K. Zhou et al., ESC: Exploration with Soft Commonsense Constraints for Zero-shot Object
  Navigation, ICML 2023 (room/object common sense on frontiers).
- N. Yokoyama et al., VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation, ICRA 2024.
- P. Anderson et al., On Evaluation of Embodied Navigation Agents, 2018 (SPL).

Multi-robot semantic navigation:
- B. Yu, H. Kasaei, M. Cao, Co-NavGPT: Multi-Robot Cooperative Visual Semantic Navigation using
  Vision Language Models, RA-L 2025. [arXiv](https://arxiv.org/abs/2310.07937)
- Enhancing Multi-Robot Semantic Navigation Through Multimodal Chain-of-Thought Score Collaboration
  (MCoCoNav), AAAI 2025. [arXiv](https://arxiv.org/abs/2412.18292)
- C. Yu et al., Learning Efficient Multi-Agent Cooperative Visual Exploration, ECCV 2022.
- A. Kashiri et al., DM3-Nav: Decentralized Multi-Agent Multimodal Multi-Object Semantic
  Navigation, 2026. [arXiv](https://arxiv.org/abs/2604.22014)

MARL and communication:
- C. Yu et al., The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO), NeurIPS 2022.
- T. Rashid et al., QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent RL, ICML 2018.
- A. Das et al., TarMAC: Targeted Multi-Agent Communication, ICML 2019.

## Acknowledgements and license

Maps, network architecture and large parts of the graph and motion code come from
[MARVEL](https://github.com/marmotlab/MARVEL) by Jimmy Chiun, Shizhe Zhang, Yizhuo Wang, Yuhong Cao
and Guillaume Sartoretti (MIT license). Files derived from MARVEL say so in their header. This
repository is released under the MIT license (see `LICENSE`).

```bibtex
@inproceedings{chiun2025marvel,
  author    = {Chiun, Jimmy and Zhang, Shizhe and Wang, Yizhuo and Cao, Yuhong and Sartoretti, Guillaume},
  title     = {MARVEL: Multi-Agent Reinforcement Learning for Constrained Field-of-View Multi-Robot Exploration in Large-Scale Environments},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2025}
}
```
