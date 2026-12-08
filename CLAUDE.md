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

Progress: E1 trained to 4,004 episodes on Colab T4 (`scripts/colab_train.ipynb`) and evaluated on 100 test maps: E1 (`14.3` steps / `0.599` SPL vs `semantic` `17.6` / `0.565`), E3 8-robot scaling (`11.3` / `0.638` vs `16.6` / `0.575`), and zero-shot E5/E6 all beat `semantic`. Remaining: E2a/E2b/E4 training runs, report, presentation.

See `README.md` for the full design and `progetto.md` for the project plan.

## Commands

Run everything from the repository root (paths in `config.py` are relative). The conda environment lives in the repo: `conda env create -p ./.conda -f environment.yml`, then `conda activate ./.conda` (git-ignored).

```bash
python -m pytest -q tests                      # unit tests (about 10 s)
bash scripts/smoke_test.sh                     # tests + baselines + tiny training + policy eval
python evaluate.py --planners nearest semantic --n-maps 100          # baselines on the test maps
python train.py                                # full training (Ray, values in config.py)
python train.py --workers 0 --smoke            # in-process tiny run, good for debugging
# scripts/colab_train.ipynb                    # Colab T4 training + Drive checkpointing (--resume)
python evaluate.py --planners policy semantic --checkpoint runs/sem_marl/model/checkpoint.pth --gifs 3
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
| `semantic_marl/agent.py` | decentralized agent: messages, graph update, observation, action decoding. `COL` = feature layout |
| `semantic_marl/privileged.py` | critic-only observation with ground truth |
| `semantic_marl/planners.py` | `PolicyPlanner`, `NearestFrontierPlanner`, `SemanticFrontierPlanner` |
| `semantic_marl/rollout.py` | `Episode`: the decision loop, rewards, metrics, training transitions |
| `semantic_marl/buffer.py` | observation compression, dynamic-padding collate, replay buffer |
| `semantic_marl/model.py` | MARVEL networks; attention via SDPA, same maths and parameters |
| `train.py` / `evaluate.py` | entry points |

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
   in `feature_flags` too.
3. **Node order.** In the critic observation the robot's own graph nodes come first, in the same
   order as in the policy observation, so current node, neighbours and other robots' indices are
   valid for both networks. Keep it that way.
4. **Same seed, same episode.** `SemanticEnv` uses separate random streams for building layout,
   start poses and targets. The same seed must give the same building and target for every planner
   and every team size, otherwise comparisons are not fair.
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
- `evaluate.py` uses a process pool; macOS starts workers with spawn, so a module constant patched
  in the parent (e.g. `planners.CLAIM_RADIUS` for `no_claims`) does not reach them. Call
  `multiprocessing.set_start_method('fork')` first, or pass the value as a parameter.
- Do not commit `runs/` or GIFs (see `.gitignore`). Commit only small result CSVs and summaries.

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
