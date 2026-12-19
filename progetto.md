# Project brief: Cooperative Semantic Object Search with Decentralized MARL

Elective in AI, credits project (DIAG, Sapienza). Supervisor: Valerio Spagnoli, PhD student at
DIAG. Team: Andrea Masciarelli, Luca Zualdi.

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

Phase 1 is complete, E1 is trained twice and the ablations E2a, E2b and E4 are trained and evaluated
in every setting, each with a second training seed (status of 14 December). Left: the report and the
presentation.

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
| Training E1 | **done**: 4,004 episodes on Colab T4, two sessions of about 5 h | `scripts/colab_train.ipynb`, checkpoint in `runs/e1/` (git-ignored, also on Drive) |
| Noisy semantics + majority-count fusion (E6) | done | `env.py`, `belief.py` |
| Evaluation suite of E1: 8 settings x (policy, semantic) x 100 maps | **done**, re-measured on 10 Dec on the reference platform | `scripts/eval_suite.py`, `results/e1_*`, `results/e1_suite.md` |
| One-command ablations (`--no-prior`, `--no-room`, `--train-algo`) stored in the checkpoint | done | `train.py`, `evaluate.py` |
| E1 replicate on the RTX 5070 (`e1_pc`, batch 128), reference for the ablations | **done**, all 8 settings | `results/e1_pc_*` |
| **Ablations E2a, E2b, E4** (about 4,000 episodes each on the RTX 5070) | **done**, all 8 settings | `results/e2a_*`, `results/e2b_*`, `results/e4_*` |
| Report tables and figures with paired statistics | done | `scripts/analyze.py`, `results/analysis/` |
| Semantics checks at test time: features zeroed, room labels shuffled (supervisor, 14 Dec) | **done** | `results/*_shuffled*`, `results/e1_pc_z*`, `semantics_check` table |
| Results with a tighter step limit (supervisor, 14 Dec) | **done**, exact from the same files | `results/analysis_budget32/`, `success_budget` table |
| Second training seed per configuration (supervisor, 14 Dec) | **done**, trained and evaluated in every setting | `results/*_s1_*`, `seeds_*` tables and figures |
| Report, presentation | to do | |

Results (100 test maps, x86-64 Linux reference platform; full tables and figures in `README.md`
and `results/analysis/summary.md`, made by `scripts/analyze.py`). Paired differences per episode
with 95% bootstrap interval and Holm-corrected permutation p:

- **Policy vs semantic frontier.** The full model needs about 3 fewer decisions where it was trained
  (14.7 against 18.1, -3.4 [-5.2, -1.6], p = 0.005; the Colab run gives -3.1). The gain grows with 8
  robots (-4.7) and with noisy semantics (-3.9 with fusion, -19.0 without, where the baseline fails
  15% of the episodes), and disappears with 2 robots, a 20 m range or 50% message drops.
- **Semantics (E2a, E2b).** No measurable effect with perfect perception, and both ablations still
  beat the semantic baseline by about 3 steps: most of the gain comes from learned coordination.
  Semantics matters when perception degrades: without fusion, the model without prior and room
  labels needs +8.8 decisions (p = 0.018) and succeeds in 93% of the episodes.
- **Critic (E4).** The plain SAC critic needs as many steps as the full model, reaches a higher SPL
  in several settings (significant with 8 robots and with noisy semantics) and trains faster: the
  privileged and attentive critic brings no benefit here.
- **Second seed.** Every configuration trained again with `--seed 1`. The gain over the semantic
  frontier replicates (full model -3.4 and -2.7 steps, pooled -3.1, p = 0.002; -4.7 with 8 robots in
  both seeds). The small ablation effects in the training setting change sign between the seeds
  (run-to-run variance of about 2 steps), so pooled no ablation differs from the full model with
  perfect perception. What replicates: E2b without fusion (+8.8 and +6.0, pooled +7.4, p = 0.001) and
  the higher SPL of E4 (+0.062 with 4 robots, p = 0.001). Both seeds of the full model get slower with
  shuffled labels or zeroed features (1.5 to 4 steps), significant after correction only in SPL with
  2 robots and the features zeroed (-0.064, p = 0.006). README section "Second training seed".
- Baselines (`results/baselines.csv`): the semantic frontier beats the nearest frontier (9.0 ± 1.6
  fewer steps with 2 robots, 2.1 ± 0.8 with 4), but not thanks to the prior: the same planner with the
  prior switched off (`utility`, 18 December) is as fast. Frontier claims help the nearest-frontier
  planner (4.0 ± 0.7 steps) but are not consistent for the semantic one.

## 3. Plan

### Supervisor feedback (14 December)
Valerio finds the first results sensible and the work at a good point. He suggests:
1. **A second seed for every version, or at least the main ones.** Done for all four configurations
   trained on the RTX 5070 (`e1_pc_s1`, `e2a_s1`, `e2b_s1`, `e4_s1`), evaluated in every setting with
   the semantics checks; `analyze.py` compares seed k with seed k and pools the two seeds. The main
   conclusions hold, the small ablation effects with perfect perception do not (README section
   "Second training seed"). The second seeds used 8 rollout workers instead of 4 (same episodes and
   updates, same final training curves).
2. **A tighter step limit**, because with success close to 100% for everyone only the number of
   steps counts. Done without new runs: the policy has no notion of time, so a limit L can be applied
   to the existing evaluations exactly (checked against a run with `--max-steps 32`). README section
   "Tighter step limit"; full analysis with 32 decisions in `results/analysis_budget32/`. With 32 the
   gain in the training setting shrinks (-1.8 steps, success 93% against 87%) and stays clear with 8
   robots (+11 points of success) and with noisy perception (+18 points).
3. **Check whether the policy actually uses the semantics**, e.g. by shuffling objects between rooms
   and by zeroing the semantic features at test time on the full model. Done (README section "Does
   the policy use the semantics?"). Objects are "moved" by relabelling the rooms (every room type
   becomes another one), which keeps the episodes identical. The full model ignores the prior and
   uses the room labels a little, mostly with 2 robots; the effect differs between trainings.

### Supervisor feedback (18 December)
Valerio finds the results good, but the policy clearly uses the semantic part little. Without adding
complications to the project, we should understand why it ignores or underweights the semantics: at
the exam we must be able to justify our choices and results, even unexpected ones. The way to do it is
the ablation part, switching the components of the system on and off to see which ones count, and
intervening in that direction if needed.

Done at test time, no new training (`scripts/diagnose_semantics.py`, all tables in
`results/diagnostics/report.md`, summary in the README section "Why the policy uses the semantics so
little"):
1. **What the semantics can give in this environment, independent of the policy**: the semantic
   frontier against the same planner with the prior switched off (`utility`). No gain with 2, 4 or 8
   robots, for no weighting of the prior, and at 5 m sensor range a strong prior even tends to hurt. The old
   reading "the prior helps the heuristic" was wrong: its gain over the nearest frontier comes from
   ranking frontiers by utility.
2. **Why**: room types depend only on room size, with no spatial layout, so a label says nothing about
   unseen rooms; a room holding the target is first seen late (10.8 of 14.7 decisions for the full
   model) and the target 2 decisions after it (median).
3. **Reward**: the semantic terms are small and, along the paths driven, equal to the plain area reward.
4. **Policy**: frontier information drives the decisions; the room and target identities change about
   one decision in five during the search, the explicit prior features almost none; those choices
   barely change the outcome. Whole episodes with one input group zeroed show which components count.
5. **Intervention**: none of the cheap ones would help (shorter sensor range, more semantic reward, 2
   robots: point 1 rules them out). What would make semantics matter is a building generator with a
   spatial layout of room types, which changes the task: proposed as future work.

### Step 1: next runs (status of 14 December)
All nine trainings (E1 on Colab; `e1_pc`, `e2a`, `e2b`, `e4` and their second seeds `*_s1` on the
RTX 5070) are done and evaluated in every setting. Items 1 and 2 are done; 3 and 4 are optional
extensions if there is time before the report:

1. **A second seed per configuration** (done, about 2.3 h each on the RTX 5070, 1.5 h for E4), to tell
   real differences from run-to-run variance:
   `python train.py --run-name e1_pc_s1 --seed 1 --episodes 4000 --batch-size 128 --gpu-mem-fraction 0.85`,
   then the same with `--run-name e4_s1 --train-algo 0`, `e2b_s1 --no-prior --no-room`,
   `e2a_s1 --no-prior`. Evaluate each with `scripts/eval_suite.py` and the same tag. Since 14 December
   `--seed` also changes the order of the training maps and the buildings generated on them (before, a
   second seed saw the same 4000 training episodes as seed 0); seed 0 is unchanged, so the existing runs
   stay valid.
2. **For each second seed**, the semantics checks too (done): `--only shuffled n2_shuffled` are part of the
   suite, and for the full model `--tag e1_pc_s1_zsem --zero-features prior room --planners policy
   --only ideal n2 n8`.
3. **A harder setting** where semantics should matter with perfect perception. Not 2 robots or a
   shorter sensor range: the diagnostics of 18 December show that the prior does not help a hand-made
   planner there either. It needs buildings whose room types follow a spatial layout (future work).
4. **Training under a degraded channel** (phase 2): does the policy learn to coordinate with lost and
   delayed messages?

On Windows with an 8 GB GPU always use `--batch-size 128 --gpu-mem-fraction 0.85` (see the note in
`CLAUDE.md`). After each evaluation, `python scripts/analyze.py` rebuilds every table and figure of
the report in `results/analysis/`; numbers in the report come only from there.

### Step 2: experiments (the core of the report)
| ID | Question | How | Status |
|---|---|---|---|
| E1 | Does the learned policy beat the baselines? | `scripts/eval_suite.py --tag e1` on the 100 test maps | **done** (Colab run `results/e1_*`, RTX 5070 runs `e1_pc_*` and `e1_pc_s1_*`) |
| E2 | What does the semantic information bring? | retrain with `--no-prior` (E2a), then `--no-prior --no-room` (E2b) | **done**, two seeds (`results/e2a_*`, `results/e2b_*`, `*_s1_*`) |
| E3 | Does it generalize to other team sizes? | train with 4 robots, test with 2 and 8 (suite settings `n2`, `n8`) | **done** (zero-shot) |
| E4 | What do the critic tricks bring? | retrain with `--train-algo 0` (plain SAC) vs 3 (privileged + attentive critic) | **done**, two seeds (`results/e4_*`, `results/e4_s1_*`) |
| E5 | How much does communication matter? (optional, phase 2) | `--comm-drop`, `--comm-delay`, `--comm-range` at test time, then train with them | **zero-shot done** (retrain optional) |
| E6 | Noisy semantics (optional, phase 2) | wrong room / object labels with some probability + fusion rule | **zero-shot done** (retrain optional) |

### Step 3: write-up and presentation
Report: problem, MARVEL recap, what we changed and why (decentralization, semantics, reward),
experiments, discussion, limits. All tables and figures are ready in `results/analysis/appendix.tex`.
Next: send the first results to the supervisor, then schedule the presentation.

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

5. With perfect perception the semantic features do not change the result, while they help with
   noisy perception. Is it worth adding a harder setting (2 robots, narrower FoV) to the report, or
   is the current picture enough?

To settle inside the team:
1. Which of the next runs in Step 1 to do before the report.
2. Luca: the previous 100-map tables were measured on the Mac. They are replaced by the x86 Linux
   ones (see Practical notes); keep evaluating on Colab or on a machine that passes
   `scripts/check_platform.py` (the Windows RTX 5070 PC does).

## 5. Practical notes
- Rollouts cost about 0.1 s per decision step with 4 robots on one CPU core, so more CPU workers
  means more data. The learner runs on the GPU.
- Checkpoints, TensorBoard logs and GIFs go to `runs/<run name>/` (not committed, also on the team
  Drive under `SAI_Project_runs/`). A run folder downloaded from Drive goes to `runs/<run name>/`, never
  to the repository root (the E1 one is in `runs/e1/`). Small CSVs with results go to `results/`.
- Numbers are only comparable when measured on the same platform: the same code gives different
  episodes on macOS (ARM) and on x86-64 Linux. Everything in `results/` is from x86-64 Linux, which
  matches Colab exactly; `python scripts/check_platform.py` tells whether your machine matches too.
- Use a branch per experiment and write down the config of every run (commit hash + changed values).
- Before changing the observation or the reward, read the "Invariants" section of `CLAUDE.md`.
