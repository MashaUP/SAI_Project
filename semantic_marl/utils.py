"""
Map utilities. Most functions come from MARVEL (utils/utils.py, MIT license); the main changes are
numpy 2 compatibility and vectorized versions of the hot loops (frontier down-sampling and
line-of-sight checks), which are called thousands of times per episode.
"""
import os

import imageio.v2 as imageio
import numpy as np
from scipy import ndimage as ndi

from config import CELL_SIZE, FREE, FRONTIER_CELL_SIZE, NODE_RESOLUTION, OCCUPIED, UNKNOWN


class MapInfo:
    """A 2D grid plus the world coordinates (meters) of its (0, 0) cell."""

    def __init__(self, map, map_origin_x, map_origin_y, cell_size=CELL_SIZE):
        self.map = map
        self.map_origin_x = map_origin_x
        self.map_origin_y = map_origin_y
        self.cell_size = cell_size


# ----------------------------------------------------------------------------------------
# Coordinates
# ----------------------------------------------------------------------------------------
def get_cell_position_from_coords(coords, map_info, check_negative=True):
    coords = np.asarray(coords, dtype=float)
    single = coords.size == 2
    coords = coords.reshape(-1, 2)
    cell_x = (coords[:, 0] - map_info.map_origin_x) / map_info.cell_size
    cell_y = (coords[:, 1] - map_info.map_origin_y) / map_info.cell_size
    cells = np.around(np.stack((cell_x, cell_y), axis=-1)).astype(int)
    if check_negative:
        assert (cells >= 0).all(), (cells, coords, map_info.map_origin_x, map_info.map_origin_y)
    return cells[0] if single else cells


def get_coords_from_cell_position(cells, map_info):
    cells = np.asarray(cells).reshape(-1, 2)
    coords_x = cells[:, 0] * map_info.cell_size + map_info.map_origin_x
    coords_y = cells[:, 1] * map_info.cell_size + map_info.map_origin_y
    coords = np.around(np.stack((coords_x, coords_y), axis=-1), 1)
    return coords[0] if coords.shape[0] == 1 else coords


def coords_key(coords):
    """Hashable key of a node position (positions live on a 0.1 m rounded lattice)."""
    return (round(float(coords[0]), 1), round(float(coords[1]), 1))


# ----------------------------------------------------------------------------------------
# Free space and node lattice
# ----------------------------------------------------------------------------------------
def get_free_and_connected_map(location, map_info):
    free = map_info.map == FREE
    labeled, _ = ndi.label(free, structure=np.ones((3, 3)))
    cell = get_cell_position_from_coords(location, map_info)
    return labeled == labeled[cell[1], cell[0]]


def lattice_in_window(map_info):
    """All node-lattice positions (multiples of NODE_RESOLUTION) inside a map window."""
    x_min = map_info.map_origin_x
    y_min = map_info.map_origin_y
    x_max = map_info.map_origin_x + (map_info.map.shape[1] - 1) * map_info.cell_size
    y_max = map_info.map_origin_y + (map_info.map.shape[0] - 1) * map_info.cell_size
    if x_min % NODE_RESOLUTION != 0:
        x_min = (x_min // NODE_RESOLUTION + 1) * NODE_RESOLUTION
    if x_max % NODE_RESOLUTION != 0:
        x_max = x_max // NODE_RESOLUTION * NODE_RESOLUTION
    if y_min % NODE_RESOLUTION != 0:
        y_min = (y_min // NODE_RESOLUTION + 1) * NODE_RESOLUTION
    if y_max % NODE_RESOLUTION != 0:
        y_max = y_max // NODE_RESOLUTION * NODE_RESOLUTION
    xs = np.arange(x_min, x_max + 0.1, NODE_RESOLUTION)
    ys = np.arange(y_min, y_max + 0.1, NODE_RESOLUTION)
    t1, t2 = np.meshgrid(xs, ys)
    return np.around(np.vstack([t1.T.ravel(), t2.T.ravel()]).T, 1)


def get_updating_node_coords(location, updating_map_info, check_connectivity=True):
    """Lattice positions that are free (and connected to `location`) in a map window."""
    nodes = lattice_in_window(updating_map_info)
    cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
    if check_connectivity:
        mask_map = get_free_and_connected_map(location, updating_map_info)
    else:
        mask_map = updating_map_info.map == FREE
    keep = mask_map[cells[:, 1], cells[:, 0]]
    return nodes[keep].reshape(-1, 2)


# ----------------------------------------------------------------------------------------
# Frontiers
# ----------------------------------------------------------------------------------------
def get_frontier_in_map(map_info):
    """Free cells with at least 2 (and less than 8) unknown neighbours, down-sampled (MARVEL)."""
    m = map_info.map
    unknown = np.pad((m == UNKNOWN).astype(np.int8), 1)
    h, w = m.shape
    n_unknown = (unknown[2:, 1:w + 1] + unknown[:h, 1:w + 1] + unknown[1:h + 1, 2:] + unknown[1:h + 1, :w]
                 + unknown[:h, 2:] + unknown[2:, :w] + unknown[2:, 2:] + unknown[:h, :w])
    is_frontier = (m == FREE) & (n_unknown > 1) & (n_unknown < 8)
    ys, xs = np.nonzero(is_frontier)
    if xs.size == 0:
        return set()
    coords = get_coords_from_cell_position(np.stack((xs, ys), axis=-1), map_info).reshape(-1, 2)
    if FRONTIER_CELL_SIZE != CELL_SIZE:
        return frontier_down_sample(coords)
    return set(map(tuple, coords))


def frontier_down_sample(data, voxel_size=FRONTIER_CELL_SIZE):
    """Keep one frontier point per voxel: the one closest to the voxel corner (MARVEL rule)."""
    data = np.asarray(data).reshape(-1, 2)
    voxel = np.array(data / voxel_size, dtype=int)
    dist = np.linalg.norm(data - voxel * voxel_size, axis=1)
    order = np.lexsort((dist, voxel[:, 1], voxel[:, 0]))
    voxel_sorted = voxel[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = np.any(voxel_sorted[1:] != voxel_sorted[:-1], axis=1)
    keep = data[order[first]]
    return set(map(tuple, keep))


def is_frontier(location, map_info):
    cell = get_cell_position_from_coords(location, map_info)
    if map_info.map[cell[1], cell[0]] != FREE:
        return False
    window = map_info.map[max(cell[1] - 1, 0):cell[1] + 2, max(cell[0] - 1, 0):cell[0] + 2]
    n = int(np.sum(window == UNKNOWN))
    return 1 < n < 8


# ----------------------------------------------------------------------------------------
# Line of sight / collision
# ----------------------------------------------------------------------------------------
def line_cells(start_cell, end_cells):
    """DDA rasterization of many segments that share the same start cell.

    Returns (xs, ys, valid) arrays of shape (n_segments, max_len); `valid` marks the cells that
    belong to each segment, the end cell excluded (same convention as MARVEL's Bresenham check).
    """
    end_cells = np.asarray(end_cells).reshape(-1, 2)
    d = end_cells - np.asarray(start_cell).reshape(1, 2)
    length = np.max(np.abs(d), axis=1)
    max_len = int(length.max()) if length.size else 0
    if max_len == 0:
        empty = np.zeros((len(end_cells), 1), dtype=int)
        return empty + start_cell[0], empty + start_cell[1], np.zeros_like(empty, dtype=bool)
    steps = np.arange(max_len)[None, :]
    safe_len = np.maximum(length, 1)[:, None]
    t = steps / safe_len
    xs = np.rint(start_cell[0] + t * d[:, 0:1]).astype(int)
    ys = np.rint(start_cell[1] + t * d[:, 1:2]).astype(int)
    valid = steps < length[:, None]
    return xs, ys, valid


def check_collision_batch(start, ends, map_info, blocking=(OCCUPIED, UNKNOWN)):
    """For each end point, True if the straight segment from start crosses a blocking cell."""
    ends = np.asarray(ends, dtype=float).reshape(-1, 2)
    if ends.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    start_cell = get_cell_position_from_coords(start, map_info)
    end_cells = get_cell_position_from_coords(ends, map_info).reshape(-1, 2)
    xs, ys, valid = line_cells(start_cell, end_cells)
    h, w = map_info.map.shape
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    values = np.full(xs.shape, OCCUPIED, dtype=map_info.map.dtype)
    values[inside] = map_info.map[ys[inside], xs[inside]]
    block = np.zeros(xs.shape, dtype=bool)
    for b in blocking:
        block |= values == b
    return np.any(block & valid, axis=1)


def check_collision(start, end, map_info):
    return bool(check_collision_batch(start, np.asarray(end).reshape(1, 2), map_info)[0])


# ----------------------------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------------------------
def make_gif(path, name, frame_files, fps=4):
    os.makedirs(path, exist_ok=True)
    out = os.path.join(path, f'{name}.gif')
    with imageio.get_writer(out, mode='I', duration=1.0 / fps, loop=0) as writer:
        for frame in frame_files:
            writer.append_data(imageio.imread(frame))
    for f in frame_files:
        try:
            os.remove(f)
        except OSError:
            pass
    return out
