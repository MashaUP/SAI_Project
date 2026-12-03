#!/usr/bin/env bash
# End-to-end check: unit tests, a few baseline episodes, a tiny training run and the evaluation
# of the resulting checkpoint. Takes a few minutes on a laptop CPU.
set -e
cd "$(dirname "$0")/.."
python -m pytest -q tests
python evaluate.py --planners nearest semantic --n-maps 4 --workers 1 --out results/smoke_eval.csv
python train.py --smoke --workers 0
python evaluate.py --planners policy --checkpoint runs/smoke/model/checkpoint.pth --n-maps 2 --max-steps 30 \
    --workers 1 --out results/smoke_policy.csv
echo "Smoke test OK"
