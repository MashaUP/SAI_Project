"""Render the semantic layer (room types and objects) generated for some maps.

    python scripts/show_semantic_map.py maps/test/1.png maps/test/2.png --seed 1 --out docs/media/semantic_maps.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from semantic_marl.env import SemanticEnv  # noqa: E402
from semantic_marl.plotting import semantic_rgb  # noqa: E402
from semantic_marl.semantics import OBJECTS, ROOM_COLORS, ROOM_TYPES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('maps', nargs='+')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', default='semantic_maps.png')
    args = p.parse_args()
    fig, axes = plt.subplots(1, len(args.maps), figsize=(5 * len(args.maps), 5.4))
    axes = [axes] if len(args.maps) == 1 else axes
    for ax, path in zip(axes, args.maps):
        env = SemanticEnv(path, 4, 120, 10, seed=args.seed)
        sem = env.semantics
        ax.imshow(semantic_rgb(env.ground_truth, sem.room_type, sem.object_map, dim_unknown=False))
        for inst in sem.instances:
            ax.text(inst['center'][0], inst['center'][1] - 2, OBJECTS[inst['category']], fontsize=4.5, ha='center')
            if inst['category'] in env.targets:
                ax.plot(*inst['center'], marker='*', color='gold', mec='k', ms=12)
        for loc in env.start_locations:
            c = ((loc[0] - env.origin_x) / 0.4, (loc[1] - env.origin_y) / 0.4)
            ax.plot(*c, 'o', color='tab:red', mec='k', ms=5)
        ax.set_title(f'{os.path.basename(path)}, seed {args.seed}, target: {", ".join(OBJECTS[t] for t in env.targets)} (stars)', fontsize=9)
        ax.axis('off')
    fig.legend(handles=[Patch(color=ROOM_COLORS[i], label=n) for i, n in enumerate(ROOM_TYPES)], loc='lower center',
               ncol=len(ROOM_TYPES), fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    plt.savefig(args.out, dpi=110)
    print('saved', args.out)


if __name__ == '__main__':
    main()
