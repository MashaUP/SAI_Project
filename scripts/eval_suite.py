"""
Evaluation suite of the report for one checkpoint: the learned policy and the semantic baseline on
the 100 test maps, in every setting of the E1 / E3 / E5 / E6 table.

    python scripts/eval_suite.py --checkpoint runs/e1/model/checkpoint.pth --tag e1 --workers 12
    python scripts/eval_suite.py --checkpoint runs/e2a/model/checkpoint.pth --tag e2a --only ideal
    # test-time ablation of the full model (does it use the semantic features?)
    python scripts/eval_suite.py --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc_zsem \
        --zero-features prior room --planners policy --only ideal n2 shuffled

Writes results/<tag>_<setting>.csv (+ _summary.md) through evaluate.py, then results/<tag>_suite.md:
one table with the mean of each planner and the paired difference policy - semantic per episode.
Every setting is a separate evaluate.py process, so the checkpoint's ablation switches are applied
the same way as in a manual run. Existing CSVs are kept unless --overwrite is given.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOISE = ['--room-noise', '0.25', '--obj-fn', '0.25', '--obj-fp', '0.005']
DEGRADED_CHANNEL = ['--comm-drop', '0.5', '--comm-delay', '2']

# name: (experiment, extra evaluate.py arguments)
SETTINGS = {
    'ideal': ('E1, 4 robots', []),
    'n2': ('E3, 2 robots', ['--n-agents', '2']),
    'n8': ('E3, 8 robots', ['--n-agents', '8']),
    'range20': ('E5, 20 m range', ['--comm-range', '20']),
    'drop05_delay2': ('E5, 50% drops, 2-step delay', DEGRADED_CHANNEL),
    'noise_fusion': ('E6a, noisy semantics + fusion', NOISE),
    'noise_nofusion': ('E6b, noisy semantics, no fusion', NOISE + ['--no-fusion']),
    'comm_noise': ('E5 + E6, drops + delay + noise + fusion', DEGRADED_CHANNEL + NOISE),
    # semantics check: same episodes as ideal / n2, every room type replaced by another one
    'shuffled': ('Shuffled room labels, 4 robots', ['--shuffle-rooms']),
    'n2_shuffled': ('Shuffled room labels, 2 robots', ['--n-agents', '2', '--shuffle-rooms']),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--tag', required=True, help='prefix of the result files, e.g. e1, e2a, e4')
    p.add_argument('--planners', nargs='+', default=['policy', 'semantic'])
    p.add_argument('--only', nargs='+', choices=list(SETTINGS), help='run only these settings')
    p.add_argument('--zero-features', nargs='+', default=[], choices=['prior', 'room'],
                   help='test-time ablation of the policy, passed to evaluate.py (use a new --tag)')
    p.add_argument('--n-maps', type=int, default=100)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def paired(rows, key, a='policy', b='semantic'):
    """Mean and standard error of a - b over the episodes both planners ran."""
    va = {r['map']: float(r[key]) for r in rows if r['planner'] == a}
    vb = {r['map']: float(r[key]) for r in rows if r['planner'] == b}
    common = sorted(set(va) & set(vb))
    if len(common) < 2:
        return None
    d = np.array([va[m] - vb[m] for m in common])
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), float(np.mean(d < 0)), len(d)


def suite_table(tag, names, planners=('policy', 'semantic')):
    lines = [f'# Evaluation suite `{tag}`', '',
             'Mean over the test maps (success / SPL / steps). Paired: policy - semantic per episode, '
             'mean ± standard error, and share of episodes where the policy needs fewer steps.', '',
             '| setting | ' + ' | '.join(planners) + ' | paired steps | policy fewer steps |',
             '|---|' + '---|' * len(planners) + '---|---|']
    for name in names:
        path = os.path.join(ROOT, 'results', f'{tag}_{name}.csv')
        if not os.path.exists(path):
            continue
        rows = load(path)
        cells = []
        for pl in planners:
            pr = [r for r in rows if r['planner'] == pl]
            if not pr:
                cells.append('-')
                continue
            m = lambda k: np.mean([float(r[k]) for r in pr])
            cells.append(f"{m('success'):.2f} / {m('spl'):.3f} / {m('steps'):.1f}")
        d = paired(rows, 'steps') if {'policy', 'semantic'} <= set(planners) else None
        diff = f'{d[0]:+.1f} ± {d[1]:.1f}' if d else '-'
        better = f'{d[2]:.0%}' if d else '-'
        lines.append(f'| {SETTINGS[name][0]} | ' + ' | '.join(cells) + f' | {diff} | {better} |')
    return '\n'.join(lines) + '\n'


def main():
    args = parse_args()
    names = args.only or list(SETTINGS)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    t0 = time.time()
    for name in names:
        out = os.path.join('results', f'{args.tag}_{name}.csv')
        if os.path.exists(os.path.join(ROOT, out)) and not args.overwrite:
            print(f'[{name}] {out} exists, skipped (use --overwrite)')
            continue
        cmd = [sys.executable, 'evaluate.py', '--planners', *args.planners, '--checkpoint', args.checkpoint,
               '--n-maps', str(args.n_maps), '--workers', str(args.workers), '--out', out, *SETTINGS[name][1]]
        if args.zero_features:
            cmd += ['--zero-features', *args.zero_features]
        print(f'[{name}] {" ".join(cmd[1:])}', flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    # the table covers every setting of this tag on disk, not only the ones run now
    table = suite_table(args.tag, list(SETTINGS))
    with open(os.path.join(ROOT, 'results', f'{args.tag}_suite.md'), 'w', encoding='utf-8') as f:
        f.write(table)
    print(table)
    print(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
