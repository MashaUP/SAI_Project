# Cooperative Semantic Object Search with Decentralized MARL

A team of drones with a constrained field-of-view camera has to find an object (for example a
fridge) in a large unknown building, as fast as possible. Every cell of the map has a room type and
may contain an object. Each robot builds **its own** map from its own sensor and from the messages of
its teammates, and runs **its own copy** of a shared policy that chooses the next viewpoint.

The project extends [MARVEL](https://github.com/marmotlab/MARVEL) (Chiun et al., ICRA 2025), a
graph-attention MARL planner for multi-robot exploration with constrained FoV, from pure exploration
to cooperative semantic search with an explicit decentralized communication layer.

Elective in AI project, DIAG, Sapienza University of Rome.
<!-- Authors: Andrea Masciarelli, add teammate -->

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
| target known | at least one goal node is known |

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
python train.py
tensorboard --logdir runs

# evaluate a checkpoint against the baselines and save a few GIFs
python evaluate.py --planners policy semantic nearest --checkpoint runs/sem_marl/model/checkpoint.pth --gifs 3

# phase 2 style tests: lossy channel, limited range, delays
python evaluate.py --planners semantic --comm-drop 0.5 --comm-delay 2
python evaluate.py --planners semantic --comm-range 20
```

Useful `train.py` flags: `--workers 0` (no Ray, everything in one process), `--smoke`, `--n-agents`,
`--targets`, `--comm-drop`, `--comm-delay`, `--comm-range`, `--resume`, `--run-name`.
`evaluate.py` writes one row per episode to a CSV plus a markdown summary.

Metrics: success rate, SPL (success weighted by the ratio between the shortest start-to-goal path
of the best placed robot and the path of the robot that reached the target), decision steps,
makespan (longest path among the robots), step of first detection, explored fraction, belief
divergence (average fraction of the team's knowledge that a robot is missing) and communication
volume.

## Results so far

Heuristic baselines on the 100 MARVEL test maps (same building, target and start poses for every
planner; 120 deg FoV, 10 m range, ideal channel unless stated). No trained policy yet: training is
meant to run on the GPU machine.

| planner | robots | channel | success | SPL | steps | makespan (m) | first seen (step) |
|---|---|---|---|---|---|---|---|
| nearest frontier | 2 | ideal | 1.00 | 0.465 | 32.2 ± 28.1 | 156.6 ± 135.9 | 30.8 ± 28.1 |
| semantic frontier | 2 | ideal | 1.00 | 0.523 | 22.5 ± 18.5 | 136.3 ± 113.2 | 21.7 ± 18.5 |
| nearest frontier | 4 | ideal | 1.00 | 0.534 | 20.6 ± 16.8 | 121.7 ± 102.5 | 19.6 ± 16.9 |
| semantic frontier | 4 | ideal | 1.00 | 0.565 | 17.6 ± 14.4 | 117.8 ± 97.0 | 16.5 ± 14.4 |
| semantic frontier | 4 | 50% drops, 2-step delay (stale) | 1.00 | 0.515 | 20.9 ± 16.3 | 127.3 ± 99.9 | 20.0 ± 16.4 |
| semantic frontier | 4 | 20 m range (stale) | 1.00 | 0.576 | 16.5 ± 13.5 | 110.2 ± 87.7 | 15.6 ± 13.5 |
| nearest frontier, no claims (stale) | 4 | ideal | 1.00 | 0.519 | 23.6 ± 17.9 | 120.7 ± 93.1 | 22.5 ± 17.9 |
| semantic frontier, no claims (stale) | 4 | ideal | 1.00 | 0.557 | 18.5 ± 16.9 | 124.1 ± 110.1 | 17.5 ± 17.1 |

Values are mean ± standard deviation over episodes. Since every planner runs the same 100
episodes, differences are measured per episode (paired) and reported as mean ± standard error:

- The semantic prior helps: 9.7 ± 1.6 fewer steps with two robots (better in 75% of the episodes)
  and 3.0 ± 0.7 fewer with four (58%). Makespan changes less, because the semantic planner accepts longer
  moves towards promising rooms, and the SPL gain is only clear with two robots.
- Communication matters: with 50% message drops and a 2-step delay the semantic planner needs
  3.3 ± 0.9 more steps. A 20 m range limit made no significant difference (-1.1 ± 0.7 steps), probably
  because at the start the robots are close to each other and later the shared frontiers matter less.
- The simple coordination rule (a robot avoids frontiers within 10 m of the goal claimed by a
  lower-id teammate) is worth 3.8 ± 0.7 steps for the nearest-frontier planner, but nothing
  significant for the semantic one (0.9 ± 1.2). This is the gap a learned decentralized policy should
  close: deciding who goes to which promising room.

Rows marked *stale* (and the communication and coordination bullets above, whose numbers come from
those rows) were measured before the conflict-resolution, SPL and team-reward fixes and have not been re-run;
the ideal-channel rows were re-run after them.

Per-episode results are in `results/` (CSV files and markdown summaries).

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
scripts/                   smoke test, semantic map rendering
tests/                     unit tests
results/                   evaluation CSVs and summaries
```

## Roadmap and research questions

Phase 1 (ground truth, synchronized):
- [x] semantic simulator, decentralized pipeline, baselines, training pipeline
- [ ] train the policy on the GPU and compare with the baselines
- [ ] ablations: without prior features, without room features, plain SAC critic (`TRAIN_ALGO = 0`)
- [ ] generalization to other team sizes (train with 4, test with 2 and 8) and other FoV / range

Phase 2 (optional):
- [ ] noisy semantics (wrong room or object labels) with a proper fusion rule in `LocalBelief.fuse`
- [ ] lossy, delayed and range-limited communication during training, not only at test time
- [ ] asynchronous decisions (robots replan when they arrive, not all together)
- [ ] learn what to communicate (TarMAC-style attention) instead of sending every new cell

Questions worth answering in the report: does the learned policy split the team between promising
rooms better than claims on frontiers do? How much of the gain comes from the prior versus the
room labels? How does performance degrade with the channel, and does training under a bad channel
help?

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
