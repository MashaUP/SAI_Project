# Results

Evaluation outputs on the 100 MARVEL test maps: one row per episode in each CSV, aggregated table
in the matching `_summary.md`. Every planner runs the same episodes (building, target, start poses),
so differences can be measured per episode (paired). 120 deg FoV, 10 m sensor range, 4 robots and
ideal channel unless stated.

Files written on 14 December have four more columns: `room_shuffle`, `max_steps`, and `use_prior` /
`use_room` (the feature switches the policy saw; empty for the baselines).

**Reference platform.** The `e1` and baseline files were generated on x86-64 Linux (Intel Xeon with
AVX-512, Python 3.13, numpy 2.5, torch 2.15), which gives exactly the same episodes as Colab. The
`e1_pc`, `e2a`, `e2b`, `e4` and second-seed (`*_s1_*`) files come from the Windows RTX 5070 PC, which passes
`check_platform.py` and gave identical episodes to the Linux reference (checked on 100 of 100). The same code
gives different episodes on other platforms (e.g. macOS on ARM), because tiny floating-point
differences change a few decisions and then the rest of the episode. Only compare numbers measured on
the same platform; `python scripts/check_platform.py` tells whether a machine matches this one.

| File | Content |
|---|---|
| `e1_<setting>.csv`, `e1_suite.md` | E1 checkpoint (`runs/e1`, Colab, 4,004 episodes) and the semantic baseline in every report setting, made by `scripts/eval_suite.py` |
| `e1_pc_<setting>.csv`, `e1_pc_suite.md` | E1 retrained on the RTX 5070 (`runs/e1_pc`, batch 128), reference for the ablations |
| `e2a_*`, `e2b_*`, `e4_*` | ablations `--no-prior`, `--no-prior --no-room`, `--train-algo 0` (RTX 5070, batch 128), all 8 settings |
| `e1_pc_s1_*`, `e2a_s1_*`, `e2b_s1_*`, `e4_s1_*` | the same four configurations trained again with `--seed 1` (RTX 5070, batch 128, 8 rollout workers), every setting including the shuffled ones; `e1_pc_s1_zsem_*` is the zeroed-features check of the second full model |
| `<run>_shuffled.csv`, `<run>_n2_shuffled.csv` | semantics check: room labels shuffled at test time (`--shuffle-rooms`), same episodes as `ideal` / `n2`; semantic baseline in the `e1_pc` files |
| `e1_pc_zprior_*`, `e1_pc_zsem_*` | semantics check: the full model with the prior, or the prior and the room one-hot, zeroed at test time (`--zero-features`), 2 / 4 / 8 robots |
| `analysis_budget32/` | `python scripts/analyze.py --budget 32`: every table and figure with a 32-decision limit (exact, from the same files) |
| `baselines.csv` | nearest frontier and semantic frontier, 2 and 4 robots, ideal channel |
| `comm_drop05_delay2.csv` | semantic frontier, 50% message drops and 2-step delay (semantic rows of `e1_drop05_delay2.csv`) |
| `comm_range20.csv` | semantic frontier, 20 m communication range (semantic rows of `e1_range20.csv`) |
| `no_claims.csv` | both baselines, frontier claims disabled (`CLAIM_RADIUS < 0`) |
| `analysis/` | output of `python scripts/analyze.py`: `summary.md` (all tables + key paired comparisons), `tables/*.md` and `*.tex`, `figures/*.pdf` and `*.png`, `appendix.tex` and `figures.tex` for the report, `data/` (tidy CSVs behind the figures) |

Settings of `scripts/eval_suite.py`: `ideal`, `n2` and `n8` (team size), `range20`,
`drop05_delay2` (50% drops, 2-step delay), `noise_fusion` (room noise 0.25, object false negatives
0.25, object false positives 0.005, majority-count fusion), `noise_nofusion` (same noise,
overwrite), `comm_noise` (drops + delay + noise + fusion).

Reproduce:

```bash
python scripts/eval_suite.py --checkpoint runs/e1/model/checkpoint.pth --tag e1 --overwrite
python scripts/eval_suite.py --checkpoint runs/e2a/model/checkpoint.pth --tag e2a --overwrite   # same for e1_pc, e2b, e4
python scripts/eval_suite.py --checkpoint runs/e2a_s1/model/checkpoint.pth --tag e2a_s1 --overwrite   # second seeds, same for e1_pc_s1, e2b_s1, e4_s1
python scripts/eval_suite.py --checkpoint runs/e1_pc_s1/model/checkpoint.pth --tag e1_pc_s1_zsem --zero-features prior room --planners policy --only ideal n2 n8
python scripts/analyze.py
python scripts/analyze.py --budget 32
python scripts/eval_suite.py --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc_zsem --zero-features prior room --planners policy --only ideal n2 n8
python scripts/eval_suite.py --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc_zprior --zero-features prior --planners policy --only ideal n2 n8
python evaluate.py --planners nearest semantic --n-agents 2 4 --n-maps 100 --out results/baselines.csv
```

The `no_claims` run sets `semantic_marl.planners.CLAIM_RADIUS = -1` before calling `evaluate.main()`,
with `multiprocessing.set_start_method('fork')` so the worker processes keep the patch.

Report material: `python scripts/analyze.py` reads every CSV here (a file `<tag>_<setting>.csv` holds
the policy of `runs/<tag>`) and the TensorBoard logs in `runs/*/tb`, and rewrites `analysis/`. In the
LaTeX report: `\usepackage{booktabs, graphicx, makecell, adjustbox}`, set
`\newcommand{\analysisdir}{<path to results/analysis>/}` and `\input{\analysisdir appendix}` (or single
tables with `\input{\analysisdir tables/ablations}`).

## diagnostics/

Why the policy uses the semantics so little (supervisor's question of 18 December), all at test time on
the trained checkpoints, 4 robots, ideal channel, same 100 test episodes. `report.md` holds every table,
`tables/` and `figures/` the same in LaTeX and PDF/PNG (`\input{<path>/diagnostics/appendix}`).

- `baselines_utility.csv`: the `utility` planner (semantic frontier with the prior switched off) with 2, 4
  and 8 robots; `baselines_nearest_n8.csv`: nearest frontier with 8 robots.
- `timing_<planner or run>_n4[_r5].csv`: per episode, when the team first sees a room that holds the target
  and the target itself, how relevant the area explored until then is, the reward split into its terms, and
  how much the prior narrows the search; `_r5`: 5 m sensor range instead of 10 m; `semantic_w<w>`: the
  semantic planner with weight w of the plain frontier count (default 0.1); `expected`: the semantic
  planner with corridor and unknown frontier cells at the prior expected in an unseen room.
- `inputs_<run>_n4.csv`: one row per decision of the greedy policy: whether the chosen node changes when one
  input group is shuffled across the nodes, when the room types are renamed (corridors kept) or when the
  target is swapped; `episodes/` holds the episodes themselves, identical to `results/<run>_ideal.csv` except
  map 99 of `e1_pc_s1` (22 steps here, 31 in the evaluation run on the Windows PC: a near-tie of the policy
  resolved differently), which is why knockouts are paired with the `timing_<run>` episodes of this machine.
- `knockout_<run>_<group>_n4.csv`: whole episodes with one input group zeroed (the semantic groups come from
  `results/<run>_zprior_*` and `<run>_zsem_*`).

```bash
python scripts/diagnose_semantics.py timing --planners semantic utility nearest semantic@0.3 semantic@1 semantic@3
python scripts/diagnose_semantics.py timing --planners semantic utility semantic@0.3 semantic@1 semantic@3 --sensor-range 5
python scripts/diagnose_semantics.py timing --planners expected                       # also with --sensor-range 5
python scripts/diagnose_semantics.py timing --planners policy --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc   # also e1_pc_s1, e2b
python scripts/diagnose_semantics.py inputs --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc                    # also e1_pc_s1, e2b
python scripts/diagnose_semantics.py knockout --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc --groups frontiers guidepost teammates visited   # also e1_pc_s1
python evaluate.py --planners utility --n-agents 2 4 8 --n-maps 100 --out results/diagnostics/baselines_utility.csv
python evaluate.py --planners nearest --n-agents 8 --n-maps 100 --out results/diagnostics/baselines_nearest_n8.csv
python scripts/diagnose_semantics.py report
```
