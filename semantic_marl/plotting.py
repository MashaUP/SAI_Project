"""Frame rendering for GIFs: ground truth (left) and the local map of robot 0 (right)."""
import os
import tempfile

import matplotlib

matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Wedge

from config import CELL_SIZE, FREE, OCCUPIED, UNKNOWN
from semantic_marl.semantics import OBJECT_COLORS, OBJECTS, ROOM_COLORS, ROOM_TYPES
from semantic_marl.utils import get_cell_position_from_coords

ROBOT_COLORS = ['tab:red', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:olive']


def semantic_rgb(occ, room, obj, unknown_value=UNKNOWN, dim_unknown=True):
    img = np.zeros(occ.shape + (3,))
    img[occ == unknown_value] = 0.55 if dim_unknown else 1.0
    img[occ == OCCUPIED] = 0.0
    free = occ == FREE
    known_room = free & (room >= 0)
    img[known_room] = ROOM_COLORS[room[known_room]]
    o = free & (obj > 0)
    img[o] = OBJECT_COLORS[obj[o] - 1]
    return img


def _draw_robots(ax, episode, cells, headings, trajectories=True):
    r = episode.sensor_range / CELL_SIZE
    for i, a in enumerate(episode.agents):
        c = ROBOT_COLORS[i % len(ROBOT_COLORS)]
        x, y = cells[i]
        ax.add_patch(Wedge((x, y), r, headings[i] - episode.fov / 2, headings[i] + episode.fov / 2, color=c, alpha=0.25, lw=0))
        ax.plot(x, y, 'o', color=c, ms=5, mec='k', mew=0.5, zorder=6)
        if trajectories and len(a.trajectory) > 0:
            traj = get_cell_position_from_coords(np.array(a.trajectory), episode.env.gt_info).reshape(-1, 2)
            traj = np.vstack([traj, [x, y]])
            ax.plot(traj[:, 0], traj[:, 1], '-', color=c, lw=1.2, zorder=5)


def render_frame(episode, step, cells, headings, out_dir=None):
    env = episode.env
    sem = env.semantics
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    targets = ', '.join(OBJECTS[t] + (' (reached)' if t in env.reached_targets else ' (seen)' if t in env.seen_targets else '')
                        for t in env.targets)

    ax = axes[0]
    ax.imshow(semantic_rgb(env.ground_truth, sem.room_type, sem.object_map, dim_unknown=False))
    known = env.team_occ != UNKNOWN
    shade = np.zeros(env.shape + (4,))
    shade[~known & (env.ground_truth == FREE)] = [0, 0, 0, 0.35]
    ax.imshow(shade)
    for inst in sem.instances:
        if inst['category'] in env.targets:
            ax.plot(*inst['center'], marker='*', color='gold', mec='k', ms=14, zorder=7)
    _draw_robots(ax, episode, cells, headings)
    ax.set_title(f'Ground truth (team-explored area unshaded)\ntarget: {targets}', fontsize=9)
    ax.axis('off')

    ax = axes[1]
    a0 = episode.agents[0]
    ax.imshow(semantic_rgb(a0.belief.occ, a0.belief.room, a0.belief.obj))
    if len(a0.nm) > 0:
        keys, _, coords, _, _ = a0.nm.graph_arrays()
        nc = get_cell_position_from_coords(coords, a0.belief.map_info).reshape(-1, 2)
        util = np.array([a0.nm.nodes[k].utility for k in keys])
        ax.scatter(nc[:, 0], nc[:, 1], c=np.where(util > 0, 'k', 'w'), s=4, zorder=4, linewidths=0)
    ty, tx = a0.belief.target_cells(a0.remaining_targets + list(a0.reached))
    if len(ty):
        ax.plot(tx.mean(), ty.mean(), marker='*', color='gold', mec='k', ms=14, zorder=7)
    for j, info in a0.teammates.items():
        c = get_cell_position_from_coords(info['location'], a0.belief.map_info)
        ax.plot(c[0], c[1], 's', color=ROBOT_COLORS[j % len(ROBOT_COLORS)], ms=5, mec='k', mew=0.5, zorder=6)
    me = cells[0]
    ax.plot(me[0], me[1], 'o', color=ROBOT_COLORS[0], ms=6, mec='k', zorder=6)
    ax.set_title(f'Local map of robot 0 (own sensing + messages)\nstep {step}   team path {max(a.travel_dist for a in episode.agents):.0f} m', fontsize=9)
    ax.axis('off')
    handles = [Patch(color=ROOM_COLORS[i], label=n) for i, n in enumerate(ROOM_TYPES)]
    fig.legend(handles=handles, loc='lower center', ncol=len(ROOM_TYPES), fontsize=7, frameon=False)
    plt.tight_layout(rect=(0, 0.05, 1, 0.96))
    out_dir = out_dir or tempfile.gettempdir()
    path = os.path.join(out_dir, f'frame_{os.getpid()}_{episode.episode_id}_{len(episode.frames):04d}.png')
    plt.savefig(path, dpi=80)
    plt.close(fig)
    return path
