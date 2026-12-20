# CLAUDE.md

Guidance for Claude Code (and for humans) working in this repository.

## What this repo is

Decentralized multi-robot **semantic object search** trained with MARL, built on top of
[MARVEL](https://github.com/marmotlab/MARVEL) (ICRA 2025). A team of drones with a constrained
field-of-view camera must find an object category (e.g. "fridge") in large 2D indoor maps. Every
free cell has a room type and may hold an object. Each robot builds its own map from its own sensor
and from the messages of its teammates, and runs its own copy of the same policy. The policy outputs
the next viewpoint (neighbouring graph node + heading). Training is CTDE (SAC with a privileged
centralized critic), as in MARVEL.

Phase 1 (current): ground-truth, noise-free, synchronized observations, ideal channel.
Phase 2 (E5/E6): degraded channel (`COMM_RANGE`, `COMM_DROP_PROB`, `COMM_DELAY`) and noisy semantic
observations (`ROOM_NOISE_PROB`, `OBJ_FN_PROB`, `OBJ_FP_PROB`, `SEMANTIC_FUSION` per-class majority
count fusion in `LocalBelief.fuse`) are implemented and off by default (`0.0`).

Progress (18 December): E1 trained to 4,004 episodes on Colab T4 (`runs/e1/`) and again on the RTX 5070 (`runs/e1_pc/`, batch 128, the reference for the ablations); ablations E2a (`--no-prior`), E2b (`--no-prior --no-room`) and E4 (`--train-algo 0`) trained on the RTX 5070. The four RTX 5070 configurations also have a second training seed (`--seed 1`, run names `<run>_s1`, 8 rollout workers instead of 4). Every run is evaluated in all suite settings (`results/<run>_*.csv`, `results/<run>_suite.md`) on platforms that reproduce the x86-64 Linux reference (see Reproducibility), including the supervisor's semantics checks (shuffled room labels; features zeroed at test, tags `e1_pc_zprior` / `e1_pc_zsem` / `e1_pc_s1_zsem`); `results/analysis/` holds the report tables and figures (main tables on the first seed, `seeds_*` tables and figures per seed and pooled) and `results/analysis_budget32/` the same with a 32-decision limit. On 18 December the supervisor asked why the policy uses the semantics so little: `scripts/diagnose_semantics.py` answers it at test time (what the prior is worth to a hand-made planner, when the target's room is seen, the reward split, which inputs drive each decision, whole episodes with one input group zeroed), report in `results/diagnostics/report.md` and README section "Why the policy uses the semantics so little". Remaining: report, presentation.

See `README.md` for the full design and `progetto.md` for the project plan.

## Commands

Run everything from the repository root (paths in `config.py` are relative). The conda environment lives in the repo: `conda env create -p ./.conda -f environment.yml`, then `conda activate ./.conda` (git-ignored).

```bash
python -m pytest -q tests                      # unit tests (about 10 s)
bash scripts/smoke_test.sh                     # tests + baselines + tiny training + policy eval
python evaluate.py --planners nearest semantic --n-maps 100          # baselines on the test maps
python train.py                                # full training (Ray, values in config.py)
python train.py --workers 0 --smoke            # in-process tiny run, good for debugging
python train.py --run-name e2a --no-prior      # ablations: e2b = --no-prior --no-room, e4 = --train-algo 0
python train.py --run-name e2e5_a2k --e2e --aux-weight 1 --prior-anneal 2000 --sensor-range 5 --episodes 4000   # end-to-end semantics (docs/end_to_end_semantics_plan.md)
# same run continued with the reward fixes (reach bonus 50, room-of-the-target reward, MARVEL terms annealed to 0.1, no
# exploration reward once the target is known) into a new run; --resume-from continues the new run's own checkpoint later
python train.py --run-name e2e5_fix --resume-from runs/e2e5_a2k/model/checkpoint.pth --e2e --aux-weight 1 --prior-anneal 2000 --sensor-range 5 --episodes 1800 --target-reward 50 --room-weight 2 --explore-final 0.1 --explore-off-when-known
# scripts/colab_train.ipynb                    # Colab T4 training + Drive checkpointing (--resume)
python evaluate.py --planners policy semantic --checkpoint runs/e1/model/checkpoint.pth --gifs 3
python scripts/eval_suite.py --checkpoint runs/e1/model/checkpoint.pth --tag e1   # all report settings
python scripts/check_platform.py               # does this machine reproduce results/? (15 s)
python scripts/analyze.py                      # report tables + figures -> results/analysis/ (10 s)
python scripts/analyze.py --budget 32          # same analysis with a 32-decision limit -> results/analysis_budget32/
# semantics checks (test time only): shuffled room labels are suite settings (shuffled, n2_shuffled);
# features zeroed on the full model go to a new tag
python scripts/eval_suite.py --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc_zsem --zero-features prior room --planners policy --only ideal n2 n8
# why the semantics count so little (test time, files in results/diagnostics/, then `report`)
python scripts/diagnose_semantics.py timing --planners semantic utility nearest semantic@1   # what the prior is worth to a heuristic
python scripts/diagnose_semantics.py timing --planners policy --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc
python scripts/diagnose_semantics.py inputs --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc     # which inputs drive each decision
python scripts/diagnose_semantics.py knockout --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc --groups frontiers guidepost
python scripts/diagnose_semantics.py report
tensorboard --logdir runs
python scripts/show_semantic_map.py maps/test/1.png --out /tmp/sem.png
```

## Code map

| File | Role |
|---|---|
| `config.py` | every constant and default. Geometry equals MARVEL on purpose |
| `semantic_marl/semantics.py` | room segmentation of MARVEL maps, room types, object placement, `OBJECT_ROOM_PRIOR` |
| `semantic_marl/sensor.py` | vectorized FoV raycaster, returns the observed cells |
| `semantic_marl/env.py` | ground truth only: map, semantics, GT graph, targets, success, team map for metrics |
| `semantic_marl/belief.py` | `Packet` (observed cells + labels) and `LocalBelief` (one robot's map) |
| `semantic_marl/comm.py` | `Message`, `CommChannel` (range / drop / delay), `resolve_conflicts` |
| `semantic_marl/node_manager.py` | per-robot exploration graph (MARVEL logic, dict-based, scipy Dijkstra) |
| `semantic_marl/agent.py` | decentralized agent: messages, graph update, observation, action decoding. `COL` = feature layout; `--e2e` appends 21 raw columns (frontier cells per room type, objects seen), 51 in all |
| `semantic_marl/privileged.py` | critic-only observation with ground truth |
| `semantic_marl/planners.py` | `PolicyPlanner`, `NearestFrontierPlanner`, `SemanticFrontierPlanner`, `UtilityFrontierPlanner` (the semantic one without the prior), `ExpectedSemanticFrontierPlanner` (`expected`: corridor and unknown frontier cells worth the prior expected in an unseen room, `relevance_with_unknown`) |
| `semantic_marl/rollout.py` | `Episode`: the decision loop, rewards, metrics, training transitions; with `--e2e` the reward ingredients (`reward_parts`), re-weighted at sampling by `buffer.blend_reward` |
| `semantic_marl/buffer.py` | observation compression, dynamic-padding collate, replay buffer |
| `semantic_marl/model.py` | MARVEL networks; attention via SDPA, same maths and parameters |
| `train.py` / `evaluate.py` | entry points |
| `scripts/eval_suite.py` | every report setting for one checkpoint, paired table `results/<tag>_suite.md` |
| `scripts/check_platform.py` | checks that this machine gives the same episodes as `results/` |
| `scripts/analyze.py` | every report table (Markdown + LaTeX) and figure (PDF + PNG) from `results/*.csv` and `runs/*/tb`, paired statistics |
| `scripts/diagnose_semantics.py` | test-time diagnostics of the use of semantics (timing, input permutation, knockouts), report in `results/diagnostics/` |

## Invariants: do not break these

1. **Decentralization.** Agent-side code (`agent.py`, `planners.py`, anything that builds a policy
   observation) must never read ground truth: no `env.ground_truth`, `env.semantics`,
   `env.gt_graph`, `env.team_occ`, `env.target_goal_nodes`. A robot only knows what arrived as a
   `Packet` from `env.sense*` (its own sensor) or inside a `Message`. Ground truth is allowed only in
   `privileged.py` (critic input), in the reward and in the metrics (`rollout.py`), which is fine
   under CTDE because none of it is used at execution time.
2. **Feature layout.** Node features are addressed through `COL` in `agent.py`. Changing
   `NODE_INPUT_DIM` or the column order makes old checkpoints unusable. `privileged.py` reuses the
   same columns plus one final "explored" flag. If you add a feature, update `COL`,
   `NODE_INPUT_DIM`, `privileged.py`, the README feature table and the tests. The ablation flags
   (`USE_PRIOR_FEATURES`, `USE_ROOM_FEATURES`) zero columns without changing the size, so they are
   saved in the checkpoint and `check_feature_flags` refuses a mismatch; a new flag of that kind goes
   in `feature_flags` too. Set them with `train.py --no-prior / --no-room` (environment variables
   `SEMMARL_USE_PRIOR` / `SEMMARL_USE_ROOM`, read by `config.py` in every process, Ray workers
   included), never by editing `config.py`; `evaluate.py` applies the ones stored in the checkpoint.
   The critic type (`--train-algo`) is stored as `train_algo` and checked on `--resume` too.
3. **Node order.** In the critic observation the robot's own graph nodes come first, in the same
   order as in the policy observation, so current node, neighbours and other robots' indices are
   valid for both networks. Keep it that way.
4. **Same seed, same episode.** `SemanticEnv` uses separate random streams for building layout,
   start poses and targets (plus semantic noise and the room-label shuffle, spawned after them so
   they never shift the others). The same seed must give the same building and target for every
   planner and every team size, otherwise comparisons are not fair.
5. **Deterministic, order-independent rules.** Any rule that several robots evaluate on their own
   (conflict resolution, claims) must break ties with something global (coordinates, ids), never
   with the local node order: local graphs are built in different orders. A robot that loses a
   conflict moves to a free graph neighbour of its own node (`rollout.alternative_node`), never to
   an arbitrary node: anything else can cross a wall or leave it standing still.
6. **Mask conventions (MARVEL).** `edge_mask`: 0 = edge, 1 = no edge. Padding masks: 1 = padded.
   The current node is masked in the action space (robots always move).
7. **MARVEL parity.** `CELL_SIZE`, `NODE_RESOLUTION`, `FRONTIER_CELL_SIZE`, `NUM_ANGLES_BIN`,
   `K_SIZE` stay as in MARVEL so their maps and architecture remain valid.

## Conventions

- Everything in English: code, comments, docs, commit messages.
- Comments explain why, not what. Keep functions small and vectorize hot paths with numpy
  (graph updates run N times per robot per step).
- New parameters go in `config.py`; if they are worth sweeping, also add a CLI flag to `train.py`
  and `evaluate.py`.
- Run `python -m pytest -q tests` before committing. For behaviour changes also run a small
  `evaluate.py` comparison and look at a GIF (`--gifs 2`): the simulator is easy to break silently.
- After a change that alters behaviour, re-run every file in `results/` (commands in
  `results/README.md`) and update the tables in `README.md` and `progetto.md`, or mark the rows stale.
  Then re-run `python scripts/analyze.py`: the report tables and figures come only from there, never
  copy numbers by hand. Statistics are paired by episode (bootstrap interval, sign-flip permutation
  test, Holm per family); a new run tag `<tag>_<setting>.csv` is picked up automatically, add its
  label and color to `METHODS` in `scripts/analyze.py`.
- Text files are written as UTF-8 explicitly (`encoding='utf-8'`): the Windows default (cp1252) breaks
  the ± in the markdown summaries.
- `evaluate.py` uses a process pool; macOS starts workers with spawn, so a module constant patched
  in the parent (e.g. `planners.CLAIM_RADIUS` for `no_claims`) does not reach them. Call
  `multiprocessing.set_start_method('fork')` first, or pass the value as a parameter.
- Do not commit `runs/` or GIFs (see `.gitignore`). Commit only small result CSVs and summaries.
  A run folder downloaded from Drive goes to `runs/<run name>/`, never to the repository root.
- **Reproducibility across platforms.** Episodes are deterministic on one platform but not across
  platforms: the same commit gave different episodes on macOS (ARM) and on x86-64 Linux (ray rounding
  and score ties flip on tiny floating-point differences, then the whole episode changes). Everything
  in `results/` is measured on x86-64 Linux, which matches Colab exactly. Compare only numbers measured
  on the same platform; `python scripts/check_platform.py` tells whether a machine matches.

## Recipes

- **New reward term**: compute its ingredients in `Episode.execute` or `Episode.run`, add a weight
  in `config.py`, document it in the README reward table. Remember that team terms are shared by all
  robots and individual terms drive credit assignment. A term that uses the room prior (`relevance_of_room_types`,
  `OBJECT_ROOM_PRIOR`) must be neutralized when `USE_PRIOR_FEATURES = False`, otherwise ablation E2 still
  leaks the prior through the reward (see the novel-area term in `Episode.execute`).
- **Noisy observations (E6, implemented)**: `ROOM_NOISE_PROB`, `OBJ_FN_PROB`, `OBJ_FP_PROB`, and
  `SEMANTIC_FUSION` in `config.py` (CLI flags `--room-noise`, `--obj-fn`, `--obj-fp`, `--no-fusion`
  in `train.py` and `evaluate.py`). `SemanticEnv._packet_from_cells` corrupts labels with an
  independent RNG stream (preserving same-seed layouts) and `LocalBelief.fuse` uses per-class
  majority counts. Off by default (`0.0`).
- **Semantics checks (does the policy use semantics?)**: two test-time interventions, no retraining.
  `--shuffle-rooms` (`ROOM_LABEL_SHUFFLE`) maps every non-corridor room type to another one with a
  per-episode derangement in `SemanticEnv._packet_from_cells`: same episode, wrong labels, so a
  planner that ignores room labels (nearest frontier, E2b) gives identical episodes. `--zero-features
  prior room` zeroes feature columns of a model trained with them (`check_feature_flags(..., zeroed)`
  accepts exactly that difference); use a new tag `<tag>_zprior` / `<tag>_zsem`, which `analyze.py`
  compares with `<tag>` on the same episodes.
- **Which inputs does the policy use?** `scripts/diagnose_semantics.py inputs` runs the greedy policy (same
  episodes as `evaluate.py`) and, at every decision, shuffles one input group across the nodes (`GROUPS`), renames
  the room types (corridors kept) or swaps the target, and records whether the chosen node changes; `knockout`
  zeroes a group for whole episodes. A new input group goes in `GROUPS` (columns of `COL` and/or per-node
  observation arrays). Test-time variants never change the observation the policy acts on in `inputs`, only the
  copies it is probed with. The `utility` planner is the semantic frontier planner with the prior switched off:
  compare a semantic heuristic with it, not with the nearest frontier, to measure what the prior is worth.
- **Second seeds**: `train.py --seed s` changes network initialization, action and replay sampling, the map order
  (`map_order`) and the training buildings (`episode_seed` = episode number + 1,000,000 x s). Seed 0 must keep
  the original sequence, so the runs in `results/` stay reproducible. Name the runs `<run>_s<s>`; the seed is
  stored in the checkpoint and checked on `--resume`. `analyze.py` keeps every main table on the first seed and
  writes `seeds_*` tables and figures: seed k against seed k on the same episodes, plus the pooled difference
  (per-episode difference averaged over seeds, Holm per family). Test-time variants of a seed are
  `<run>_s<s>_zsem` etc.
- **Step limit**: the policy has no notion of time, so a limit L can be applied after the fact
  (success only if solved in at most L steps): `analyze.py --budget L`. Checked against a real run
  with `--max-steps 32`; keep it that way (no time feature in the observation) or re-evaluate.
- **Unsynchronized robots (phase 2)**: start from `COMM_DELAY` / `COMM_DROP_PROB`; true asynchrony
  needs robots that decide at different times (an event queue in `Episode.run`).
- **New planner**: subclass `_FrontierPlanner` or implement `act(agent, obs, aux)` returning
  `agent.decode_action(action_index, obs, aux)`; register it in `make_planner` and in the
  `--planners` choices of `evaluate.py`.

## Performance notes

- One decision step with 4 robots costs about 0.1 s on one CPU core (graph updates around every
  teammate, observation building, privileged observation). Rollouts parallelize with Ray workers.
- The learner pads batches to the largest graph in the batch (not to a fixed size). Critic graphs
  include all ground-truth nodes (about 250 to 400 nodes), so the update is critic-bound: critic
  inputs are sorted by size and padded per chunk (`CRITIC_CHUNKS`), and one critic forward serves
  both the policy and the critic losses. One update at batch 256 takes about 1.4 s on a T4.
- On Colab (2 vCPUs) the rollouts, not the learner, limit the episode rate.
- PyTorch for RTX 50xx GPUs (sm_120) must be >= 2.7 built with CUDA >= 12.8.
- Windows does not raise an out-of-memory error when the GPU is full: the driver moves memory to
  system RAM ("shared GPU memory") and every update gets about ten times slower. Batches have
  different graph sizes, so PyTorch's block cache grows until that happens. On the RTX 5070 Laptop
  (8 GB) batch 256 never fits and batch 128 slowed from 0.4 s to 3.5 s per update after ~200
  episodes. Use `--batch-size 128 --gpu-mem-fraction 0.85` there (about 0.5 s per update, 6.3 GB
  stable; E4 0.33 s). With the cap a real out-of-memory error replaces the slowdown: `train.py`
  drops that batch, empties the cache and samples again (`Speed/oom_dropped_batches`, zero in all
  runs so far). TensorBoard logs `Speed/update_seconds` and `Speed/gpu_reserved_gb` to spot it.
