# Plan: end-to-end semantics (branch `feat/end-to-end-semantics`)

Status: implemented (see Deviations at the end). Nothing here changes the existing runs: the new
observation is behind a flag, and with the flag off every file behaves exactly as on `main`.

## Why

Today two node features are computed from the hand-written table `OBJECT_ROOM_PRIOR`
(`relevance` = P(target | room of the node), `sem_utility` = frontier cells weighted by that
prior), and the novel-area reward is weighted by it too. The diagnostics and the `expected`
planner show two problems with that: the prior gives corridors and unknown space the same weight
as a room of the wrong type (0), and it is knowledge we hand to the network instead of letting it
learn. Goal: the policy sees only what the robot observes, and learns the room-object relations
from experience, helped by an auxiliary loss that uses the simulator's ground truth during
training only (CTDE).

## The MDP does not change

State, actions, transition and the success rule stay as they are. What changes is:

1. the observation function (what the network is given),
2. the reward (no prior inside),
3. the training loss (one auxiliary term).

## 1. Observation (flag `--e2e`, env var `SEMMARL_E2E`, stored in the checkpoint)

| columns | name | change |
|---|---|---|
| 0-5 | dx, dy, utility, guidepost, occupancy, best_angle | unchanged (MARVEL) |
| 6-7 | sem_utility, relevance | always 0 with `--e2e` (hand-written prior) |
| 8 | goal | unchanged |
| 9-15 | room one-hot | unchanged |
| 16-28 | target one-hot | unchanged |
| 29 | target_known | unchanged (index fixed at 29, no longer `NODE_INPUT_DIM - 1`) |
| 30-37 | **frontier_rooms** (new) | frontier cells observable from the node, counted per room type of the cell: 7 types + unknown, divided by `utility_norm` like `utility` |
| 38-50 | **objects_seen** (new) | 1 for every object category the robot has observed within `OBJ_FEATURE_RADIUS` of the node (default 4 m = one node spacing) |

Appending the new columns keeps every old index valid. `NODE_INPUT_DIM` becomes 30 without the
flag (old checkpoints load) and 51 with it. Raw counts and flags only, no probabilities.

Code: `agent.py` (`COL`, `NODE_INPUT_DIM`, `build_observation`, a vectorised helper for each new
group reading `self.belief.room` / `self.belief.obj`), `config.py` (`USE_E2E_FEATURES`,
`OBJ_FEATURE_RADIUS`), `feature_flags` / `check_feature_flags` (new key `e2e`),
`evaluate.py` (applies the flag stored in the checkpoint, as for the other flags).

Critic (`privileged.py`): the same columns, filled with ground truth where it is privileged.
`relevance` stays 0 with `--e2e`; `objects_seen` of every node holds the objects actually in its
room (privileged, allowed under CTDE); `frontier_rooms` of unexplored ground-truth nodes is 0 as
`utility` is today. The explored flag stays the last column.

## 2. Reward: prior as a teacher, annealed to zero

The prior may help early in training, when the network knows nothing, but it must not define the
final objective. With `--e2e` each novel free cell is worth

    w(e) * relevance_with_unknown(room, target) + (1 - w(e)) * NOVEL_CELL_CONSTANT

where `w(e)` falls linearly from 1 to 0 over the first `PRIOR_REWARD_ANNEAL` episodes (flag
`--prior-anneal N`, default 4,000) and stays 0 afterwards. Notes:

- `relevance_with_unknown`, not `relevance_of_room_types`: the old prior gives corridors and unknown
  space 0, the same as a room of the wrong type, and would teach that mistake.
- Replay buffer: SAC reuses old transitions. Each transition stores the two ingredients (novel
  area weighted by the prior, plain novel area) for the individual and the team terms, and the
  reward is recomputed with the current `w(e)` when the batch is sampled, so the critic never mixes
  rewards made with different weights.
- At `w = 0` no number from the table reaches the agent (today's no-prior ablation still uses
  `mean_relevance(targets)`, an average of the table; `NOVEL_CELL_CONSTANT` replaces it).
- Exploration, step penalty, target seen and target reached are unchanged.

## 3. Auxiliary loss (flag `--aux-weight`, default 0)

A small head on the policy's node embeddings (after the graph encoder) predicts, for every node,
which object categories are in that node's room: 13 logits, binary cross-entropy against the
ground truth, masked to real (non-padded) nodes, added to the policy loss with weight
`AUX_LOSS_WEIGHT`. The gradient reaches the shared encoder, so the policy's node embeddings learn
the room-object relations from every observed room, not only from the rare episodes where the
target is reached.

- Labels: per node, multi-hot of the categories present in the ground-truth room of the node
  cell (`env.semantics.room_id` + `instances`). Built in `rollout.py` (ground truth is allowed
  there), stored in the transition next to `obs`, compressed like the other per-node arrays.
- The head is used only in training: `PolicyNet.forward` is unchanged, a separate method returns
  the logits. Checkpoints keep the head's weights; evaluation ignores them.
- TensorBoard: `Losses/aux_bce`, plus the aux accuracy, to see whether it learns at all.

## 4. Training (Colab T4)

- Sensor range 5 m (`--sensor-range 5`): at 10 m even the best hand-made planner gains nothing
  from semantics, so there is nothing to learn.
- Episodes: 4,000, the same budget as E1 and the ablations, so the comparison is fair. The prior in the
  reward is annealed over the first 2,000 (`--prior-anneal 2000`), so the second half trains on the
  final objective only.
- Measured on Colab T4 (20 December, 2 workers): 296 episodes/h at 5 m and about 1.3 compute units
  per hour, so a 4,000-episode run takes about 13.5 h and 17-18 units (two 2,000-episode sessions).

| run | command (on top of `--sensor-range 5`) | question |
|---|---|---|
| C (main) | `--e2e --aux-weight 1 --prior-anneal 2000 --episodes 4000` (run name `e2e5_a2k`) | does the end-to-end policy reach the hand-written prior? |
| D | `--no-prior --no-room --episodes 4000` (run name `e2b5`) | reference without semantics at 5 m |
| baselines | `evaluate.py --planners nearest utility semantic expected --sensor-range 5` | what a hand-made rule gains (CPU only) |

Ablations of the single ingredients (no aux loss, no annealing) only if there is time.

Evaluation: every setting of `eval_suite.py` at 5 m, per target category (toilet, sink, sofa, bed
first: the categories where `expected` beats `utility`), learning curves on TensorBoard, and the
aux head inspected (predicted objects per room type, against `OBJECT_ROOM_PRIOR`).

## 5. Tests

- With the flag off: observation identical to `main` (column values and size), old checkpoint loads.
- With the flag on: size 51, columns 6-7 zero, `frontier_rooms` sums to the node's frontier count,
  `objects_seen` matches a hand-built belief, no ground truth read (decentralization).
- `check_feature_flags` refuses an `e2e` mismatch.
- Aux labels match the ground-truth room contents; the aux loss decreases on a tiny overfit batch.
- Reward recomputed at sampling time equals the reward of the episode for the same `w`, and equals
  the constant-weight reward at `w = 0`.
- Privileged observation: node order unchanged, explored flag last.
- Smoke test with `--e2e --aux-weight 1 --prior-anneal 2`.

## 6. Decisions

Taken: `objects_seen` within 4 m of the node; prior in the reward annealed to zero; training on
Colab, after a measuring run.

Open:
1. `AUX_LOSS_WEIGHT`: start at 1.0 and check that the policy loss is not dominated.
2. `PRIOR_REWARD_ANNEAL` length (4,000 proposed) and `NOVEL_CELL_CONSTANT` (the mean relevance
   over all targets, so the reward keeps its size).
3. Episodes: decided, 4,000 (same budget as E1).


## Deviations from the plan (as implemented)

- `PolicyNet(..., aux_objects=0)`: the auxiliary head exists only when `--aux-weight > 0`, so checkpoints trained
  without it have exactly the old weights. Evaluation builds the head when the checkpoint has `aux_head.*` keys.
- The aux labels and the reward ingredients are stored in the transitions only when needed (`aux_labels` in the compressed
  `obs`, `reward_parts` with `--e2e`). `ReplayBuffer.sample(extras=..., prior_weight=...)` returns the labels and re-weights the reward.
- `sac_update` returns two more values (aux BCE, aux accuracy) when `aux_weight > 0`, nine otherwise.
- `--resume` refuses a different `--aux-weight`, and a different `--prior-anneal` with `--e2e`; the flag itself is checked with the feature flags.
- Not touched: `scripts/diagnose_semantics.py` groups do not list the two new column groups yet.

## Reward fixes (implemented)

Run `e2e5_a2k` (prior annealed to 0 at episode 2,000) learned to walk away from a target it had already seen (test map 76:
the goal node is a direct neighbour of all four robots at step 1, they explore 128 steps instead). Cause: with `w = 0` the
dense exploration reward is +0.4 to +1.9 per step, worth more over the rest of the house than `R_TARGET_REACHED = 20`, which
ends the episode. Fixes, all off by default (defaults reproduce the `e2e5_a2k` reward; checked on 135 transitions, maximum
difference 4e-15), switched on by flags:

- `--target-reward` (`Episode(target_reward=)`): the reward for reaching a target, 50 in the new run.
- `--room-weight` (`W_TARGET_ROOM`): novel free cells in a room that really holds a remaining, still unseen target
  (`env.in_target_room`, ground truth in the reward only). Not "rooms of the right type": the policy still has to learn which
  labels and objects predict those rooms.
- `--explore-final` (`W_EXPLORE_FINAL`): the MARVEL exploration terms are weighted `explore_final + (W_EXPLORE - explore_final) * w`,
  so they fall with the prior; the new run uses 0.1 (some push towards the unknown is still needed when nothing useful is in sight).
  They became a sixth entry of `reward_parts` (`[rest, ind_prior, ind_count, team_prior, team_count, explore]`) and
  `buffer.blend_reward(parts, prior_weight, explore_weight)` weights them at sampling time; five-part transitions still work.
- `--explore-off-when-known`: once every remaining target was seen before the step, parts 1 to 5 and the room term are 0. Step
  penalty, seen/reached bonuses and progress stay, so only reaching the target pays.
- `--resume-from PATH`: new run from another run's checkpoint (same checks, episode counter continues). Once `runs/<run-name>`
  has a checkpoint of its own, that one is continued, so a restart or another Colab chunk does not go back to the source.
  The new reward flags are stored in the checkpoint but never checked on resume.

Command (`scripts/colab_train.ipynb`, run `e2e5_fix`, `EPISODES = 1800`):

```bash
python train.py --run-name e2e5_fix --resume-from runs/e2e5_a2k/model/checkpoint.pth --e2e --aux-weight 1 --prior-anneal 2000 --sensor-range 5 --episodes 1800 --target-reward 50 --room-weight 2 --explore-final 0.1 --explore-off-when-known
```

Not done: the reward stored at collection time uses the default prior and explore weights (train.py recomputes it at sampling);
`scripts/diagnose_semantics.py` groups still lack the e2e columns.

### Outcome of `e2e5_fix` and the run from scratch `e2e5_rf`

`e2e5_fix` (resumed from `e2e5_a2k` at episode 2,286 with the fixes on) got worse. Its checkpoint at episode 2,582 on the
100 test maps at 5 m (Mac, greedy): success 0.73 (stochastic 0.88) against 0.97 for `e2e5_a2k` at episode 2,196, about 19
more steps [+12, +27], SPL -0.09 [-0.14, -0.04]. All 27 failures never see the target. On map 76 the robots start in the
target's room and leave it within three steps. Likely cause: the inherited critic still values the states before the
target is seen with the old exploration reward, so seeing the target, which now switches the dense reward off, looks like a
loss; bootstrapped values deflate slowly. From scratch the incentive is right: before the target is seen the dense reward
nets about -0.25 per step, seeing and reaching it is worth about +55.

Run `e2e5_rf`: same schedule as `e2e5_a2k` (prior annealed over 2,000 episodes, 4,000 in all), only the reward differs.

```bash
python train.py --run-name e2e5_rf --e2e --aux-weight 1 --prior-anneal 2000 --sensor-range 5 --episodes 4000 --target-reward 50 --room-weight 2 --explore-final 0.1 --explore-off-when-known
```

## Potential-based shaping (run e2e5_pot)

An offline audit of 124 real trajectories (nearest, expected, `e2e5_a2k`, `e2e5_fix` on test maps 1-30 and 76) showed that both
e2e rewards have a positive per-step flow that makes delaying pay. Per-step reward without the one-shot bonuses:

| scheme | before the target is seen | after it is seen |
|---|---|---|
| old (`e2e5_a2k`) | +0.56 to +0.76 at every `w` | +0.43 to +1.5 at every `w`: avoids reaching |
| `--explore-off-when-known` (`e2e5_rf`) | +0.75 to +0.99 at `w = 1`, +0.07 to +0.16 at `w = 0`: avoids seeing | about 0 or negative |
| potential shaping | non-potential part -0.11 to -0.50 at every `w` | no flow |

Returns under the potential scheme at `w = 1` are ordered nearest +17.1 > expected +15.0 > `e2e5_a2k` +14.7 > `e2e5_fix` +4.5.
Average exploration signal per step before the target is seen: team frontiers 0.5 * 1.34 = 0.67, room 0.22, novel area 0.16-0.19,
MARVEL individual 0.5 * 0.63 = 0.32 (0.13 at weight 0.2).

Implemented as `--potential-shaping` (`Episode._shaped_rewards`): novel-area prior and count (individual, team), the room term and
the team frontier term become `F = gamma * Phi(s') - Phi(s)` with `Phi` their running total, and `-Phi(s)` on a successful last
step. `reward_parts` keeps six entries (part 5 is 0, so `--explore-final` has nothing to anneal), so `blend_reward` re-weights the
prior exactly as before. The MARVEL individual term stays unshaped at `W_EXPLORE_IND_POTENTIAL = 0.2 < 0.25`
(see `config.py`). Telescoping is tested: on a successful episode the discounted sum of every shaped term is 0 to 1e-9; a
timeout gets no refund. Run:

```bash
python train.py --run-name e2e5_pot --e2e --aux-weight 1 --prior-anneal 2000 --sensor-range 5 --room-weight 2 --potential-shaping
```
