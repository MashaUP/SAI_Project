"""
Constrained field-of-view sensor.

MARVEL casts one Bresenham ray every 0.5 degrees and writes the ground truth directly into the
shared belief. Here the sensor only *returns* the set of observed cells (free cells along each ray
plus the first wall cell that stops it). The caller decides what to do with them: the
environment builds an observation packet with occupancy AND semantic labels for exactly those
cells, the agent fuses the packet in its own local map and forwards it to its teammates.

The robot always observes the cell it stands on (first sample of every ray), so "the robot knows
everything about its cell and about the cells in front of it within FoV and range".
"""
import numpy as np

from config import OCCUPIED, SENSOR_ANGLE_INC


def fov_raycast(robot_cell, range_cells, heading, fov, ground_truth, angle_inc=SENSOR_ANGLE_INC,
                sample_step=0.4):
    """Cells visible from `robot_cell` (x=col, y=row) inside a FoV sector.

    Args:
        robot_cell: (x, y) cell of the robot.
        range_cells: sensor range in cells.
        heading: sensor heading in degrees (MARVEL convention: 0 = +x, angles grow towards +y).
        fov: field of view in degrees (360 for an omnidirectional scan).
        ground_truth: occupancy grid (FREE / OCCUPIED).
    Returns:
        (ys, xs) integer arrays of the observed cells (unique).
    """
    if fov >= 360:
        angles = np.arange(0.0, 360.0, angle_inc)
    else:
        angles = heading - fov / 2.0 + np.arange(0.0, fov + 1e-6, angle_inc)
    angles = np.radians(angles)
    radii = np.arange(0.0, range_cells + 1e-6, sample_step)

    xs = np.rint(robot_cell[0] + np.outer(np.cos(angles), radii)).astype(int)
    ys = np.rint(robot_cell[1] + np.outer(np.sin(angles), radii)).astype(int)

    h, w = ground_truth.shape
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    occupied = np.ones(xs.shape, dtype=bool)  # outside the map blocks the ray
    occupied[inside] = ground_truth[ys[inside], xs[inside]] == OCCUPIED

    n_samples = radii.shape[0]
    has_hit = occupied.any(axis=1)
    first_hit = np.where(has_hit, occupied.argmax(axis=1), n_samples)
    keep = (np.arange(n_samples)[None, :] <= first_hit[:, None]) & inside

    flat = ys[keep] * w + xs[keep]
    flat = np.unique(flat)
    return flat // w, flat % w
