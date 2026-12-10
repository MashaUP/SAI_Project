"""
Does this machine reproduce the committed results episode by episode?

Episodes are deterministic on one platform, but not across platforms: tiny floating-point
differences (ray rounding, ties between scores) change some decisions, and one different decision
changes the rest of the episode. The same code gave different episodes on macOS (ARM) and on x86-64
Linux. `results/` is generated on x86-64 Linux (same as Colab), so numbers from a machine that fails
this check must not be compared with the committed ones: re-run the baselines there too.

    python scripts/check_platform.py            # about 15 s
"""
import csv
import os
import platform
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_MAPS = 10
KEYS = ('success', 'steps', 'makespan_dist', 'spl')


def main():
    out = os.path.join(tempfile.gettempdir(), 'check_platform.csv')
    subprocess.run([sys.executable, 'evaluate.py', '--planners', 'semantic', '--n-agents', '4', '--n-maps', str(N_MAPS),
                    '--workers', '1', '--out', out], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    with open(os.path.join(ROOT, 'results', 'baselines.csv'), newline='') as f:
        ref = {r['map']: r for r in csv.DictReader(f) if r['planner'] == 'semantic' and r['n_agents'] == '4'}
    with open(out, newline='') as f:
        mine = {r['map']: r for r in csv.DictReader(f)}
    same = [m for m in mine if all(mine[m][k] == ref[m][k] for k in KEYS)]
    print(f'{platform.system()} {platform.machine()}, Python {platform.python_version()}')
    if len(same) == len(mine):
        print(f'MATCH: {len(same)}/{len(mine)} episodes identical to results/baselines.csv, results are comparable.')
    else:
        print(f'MISMATCH: only {len(same)}/{len(mine)} episodes identical to results/baselines.csv. Do not mix numbers '
              f'from this machine with results/: evaluate every planner you compare on this machine, or use Colab / Linux.')
        sys.exit(1)


if __name__ == '__main__':
    main()
