# Project brief: Cooperative Semantic Object Search with Decentralized MARL

Elective in AI, credits project (DIAG, Sapienza). Supervisor: Valerio, PhD student in Prof.
Grisetti's group. Team: Andrea Masciarelli, (add your name).

This file is the shared starting point for the team: what was agreed with the supervisor, what is
already implemented, and what is left to do. The technical details are in `README.md`; the coding
rules for the repo are in `CLAUDE.md`.

## 1. What was agreed in the kick-off meeting

- **Focus: multi-agent RL**, not object navigation in the narrow sense. The interesting part is how
  several robots cooperate on a task. This also avoids overlap with the single-robot ObjectNav + VLM
  project.
- **Simulator: a 2D grid where each cell carries semantic information** (room type, objects such as a
  fridge). No segmenter, no VLM: semantics come from the simulator, so the effort goes into the MARL
  reward and policy.
- **Decentralized policy.** N identical policies, one per robot. Each robot sends its information to
  all the others and builds the policy observation by merging its own information with the messages
  it received. (The other group does the centralized version.)
- **Sensor model.** A robot knows everything about the cell it is in and about the cells in front of
  it, within a given field of view and range.
- **Output.** The policy returns the action / pose that the robot has to execute / reach.
- **Phase 1: ground truth, noise-free, synchronized observations.** Noise and desynchronization are
  optional, if time allows.
- **Starting point: MARVEL** (paper and code), reuse their simulator and add semantics.
- Research flavour: results do not have to be optimal. The supervisor wants to see that we read
  papers, find other useful ones, and combine pieces from them. The approach matters more than solving
  the problem.
- Hardware: own PC with an RTX 5070. AI coding tools are allowed.
- Communication with the supervisor by email; a call or a meeting at DIAG is possible for bigger
  questions or results. When the project is ready we email him and then present it.

Links: [MARVEL paper](https://arxiv.org/pdf/2502.20217), [MARVEL code](https://github.com/marmotlab/MARVEL).

## 2. What is already implemented

All of phase 1 except the actual training run.

| Piece | Status | Where |
|---|---|---|
| Semantic layer on MARVEL maps (rooms, corridors, 7 room types, 13 object categories) | done | `semantic_marl/semantics.py` |
| FoV sensor returning occupancy + room + object of the observed cells | done | `semantic_marl/sensor.py`, `env.py` |
| Object-search task (1 or more target categories, success = a robot reaches a node within 4 m of the target with line of sight) | done | `semantic_marl/env.py` |
| Per-robot local map and per-robot graph (no shared state) | done | `belief.py`, `node_manager.py`, `agent.py` |
| Communication: map deltas + poses + reached targets, then intents for collision avoidance; channel with range / drop / delay | done | `semantic_marl/comm.py` |
| Observation: MARVEL node features + semantic features (30 per node) | done | `agent.py` |
| Reward: exploration (MARVEL) + semantic novelty + target seen + target reached + progress | done | `rollout.py`, `config.py` |
| Training: SAC + privileged critic + attention over the other robots' actions (CTDE, as MARVEL) | done, smoke-tested on CPU | `train.py` |
| Baselines: nearest frontier and semantic frontier, both decentralized | done, evaluated | `planners.py` |
| Evaluation script, GIFs, unit tests | done | `evaluate.py`, `tests/` |
| **Training E1 on the GPU** | **done** (4,004 ep, Colab T4) | `scripts/colab_train.ipynb` |
| Noisy semantics + majority-count fusion (E6) | **done** (implemented + zero-shot) | `env.py`, `belief.py` |
| **Ablations (E2a, E2b, E4), report, presentation** | **to do** | |

First results (100 test maps, baselines only, ideal channel):

| planner | robots | success | SPL | steps to reach the target |
|---|---|---|---|---|
| nearest frontier | 2 | 1.00 | 0.465 | 32.2 |
| semantic frontier | 2 | 1.00 | 0.523 | 22.5 |
| nearest frontier | 4 | 1.00 | 0.534 | 20.6 |
| semantic frontier | 4 | 1.00 | 0.565 | 17.6 |

So the semantic prior already helps a hand-written planner (paired difference: 9.7 fewer steps with
2 robots, 3.0 with 4). A degraded channel (50% drops, 2-step delay) costs the semantic planner about
4 steps, and the hand-written coordination rule (frontier claims) saves about 4 steps for both
planners, but for the semantic one only in about a third of the episodes.

E1 (trained 4,004 episodes on Colab T4, 4 robots, ideal channel) beats `semantic` across all 8 zero-shot settings on the 100 test maps (0 failures except E6 without fusion):

| Experiment | `policy` (Succ / SPL / Steps) | `semantic` (Succ / SPL / Steps) |
|---|---|---|
| E1 ideal (4 robots) | **1.00 / 0.599 / 14.3** | 1.00 / 0.565 / 17.6 |
| E3 — 2 robots | **1.00 / 0.552 / 19.7** | 1.00 / 0.523 / 22.5 |
| E3 — 8 robots | **1.00 / 0.638 / 11.3** | 1.00 / 0.575 / 16.6 |
| E5 — range 20 m | **1.00 / 0.586 / 15.6** | 1.00 / 0.578 / 17.4 |
| E5 — drop 50%, delay 2 | **1.00 / 0.523 / 18.9** | 1.00 / 0.517 / 21.2 |
| E6a — noisy (`0.25/0.25/0.005`) + fusion | **1.00 / 0.567 / 14.9** | 1.00 / 0.511 / 21.3 |
| E6b — noisy, no fusion | **0.98 / 0.394 / 28.9** | 0.91 / 0.303 / 44.1 |
| E5 + E6 combined | **1.00 / 0.495 / 18.8** | 1.00 / 0.479 / 22.6 |

Details in `README.md` and `results/`.

## 3. Plan

### Step 1: get the training running on the RTX 5070 (first days)
1. Install the environment (see README, PyTorch >= 2.7 with CUDA 12.8 is mandatory for the 5070).
2. `bash scripts/smoke_test.sh` must pass.
3. Start `python train.py` with `NUM_META_AGENT` = number of CPU cores minus 2. Watch
   `tensorboard --logdir runs`: `Perf/success`, `Perf/steps`, `Losses/Entropy`.
4. Evaluate a checkpoint every few thousand episodes against the semantic baseline.

### Step 2: experiments (the core of the report)
| ID | Question | How | Status |
|---|---|---|---|
| E1 | Does the learned policy beat the baselines? | `evaluate.py --planners policy nearest semantic` on the 100 test maps | **done** (ep 4004) |
| E2 | What does the semantic information bring? | retrain with `USE_PRIOR_FEATURES = False`, then also `USE_ROOM_FEATURES = False` | **to do** |
| E3 | Does it generalize to other team sizes? | train with 4 robots, test with 2, 4, 8 (`--n-agents 2 4 8`) | **done** |
| E4 | What do the critic tricks bring? | `TRAIN_ALGO` 0 (plain SAC) vs 3 (privileged + attentive critic) | **to do** |
| E5 | How much does communication matter? (optional, phase 2) | `--comm-drop`, `--comm-delay`, `--comm-range` at test time, then train with them | **zero-shot done** (retrain optional) |
| E6 | Noisy semantics (optional, phase 2) | wrong room / object labels with some probability + fusion rule | **zero-shot done** (retrain optional) |

### Step 3: write-up and presentation
Report: problem, MARVEL recap, what we changed and why (decentralization, semantics, reward),
experiments, discussion, limits. Then email the supervisor to schedule the presentation.

### Proposed split (to discuss)
- Person A: training runs on the GPU, reward tuning, E1 / E4.
- Person B: ablations and generalization (E2 / E3), reading list and related work section.
- Together: phase 2 if there is time, report and slides.

## 4. Open questions for the supervisor
1. Is "a robot reaches a node within 4 m of the target with line of sight" a good success criterion,
   or should observing the target be enough (`SUCCESS_MODE = 'see'`)?
2. One target per episode, or several (the team has to split the work, `TARGETS_PER_EPISODE`)?
3. The co-occurrence prior P(object | room) is given to the robots as a feature. Fine as "common
   sense", or should the network learn it from room one-hot + target one-hot only (ablation E2)?
4. Is it OK to keep MARVEL's synchronous decision steps in phase 1, and to model asynchrony later
   with delays and drops?

## 5. Practical notes
- Rollouts cost about 0.1 s per decision step with 4 robots on one CPU core, so more CPU workers
  means more data. The learner runs on the GPU.
- Checkpoints, TensorBoard logs and GIFs go to `runs/<run name>/` (not committed). Small CSVs with
  results go to `results/`.
- Use a branch per experiment and write down the config of every run (commit hash + changed values).
- Before changing the observation or the reward, read the "Invariants" section of `CLAUDE.md`.
