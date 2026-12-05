# Results

Evaluation outputs of `evaluate.py` on the 100 MARVEL test maps (one row per episode in the CSV,
aggregated table in the matching `_summary.md`). Same episodes (building, target, start poses) for
every planner. 120 deg FoV, 10 m sensor range.

| File | Setting |
|---|---|
| `baselines.csv` | nearest frontier and semantic frontier, 2 and 4 robots, ideal channel |
| `comm_drop05_delay2.csv` | semantic frontier, 4 robots, 50% message drops and 2-step delay |
| `comm_range20.csv` | semantic frontier, 4 robots, 20 m communication range |
| `no_claims.csv` | both baselines, 4 robots, frontier claims disabled (`CLAIM_RADIUS < 0`) |

All files were re-run after the conflict-resolution, SPL and team-reward fixes.

Reproduce, for example: `python evaluate.py --planners nearest semantic --n-agents 2 4 --n-maps 100 --out results/baselines.csv`.
The `no_claims` run sets `semantic_marl.planners.CLAIM_RADIUS = -1` before calling `evaluate.main()`, with `multiprocessing.set_start_method('fork')` so the worker processes keep the patch (macOS defaults to spawn).
