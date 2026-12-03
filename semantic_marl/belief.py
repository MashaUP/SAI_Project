"""
Local map of one robot: occupancy + semantics, and the observation packets that fill it.

A packet is what a sensor sweep returns: a list of cells with their occupancy, room type and
object label. Packets are produced by the simulator (ground truth in phase 1), fused in the local
map of the robot that sensed them and then broadcast to the teammates, which fuse them in their
own local maps. Every robot therefore builds its policy observation only from (a) what it sensed
and (b) what it received.

Fusion rule: in phase 1 observations are noise-free, so a cell value is simply overwritten. The
`fuse` method is the single place to change for noisy observations (log-odds occupancy, class
histograms for semantics).
"""
from dataclasses import dataclass

import numpy as np

from config import FREE, UNKNOWN
from semantic_marl.utils import MapInfo


@dataclass
class Packet:
    ys: np.ndarray
    xs: np.ndarray
    occ: np.ndarray  # FREE / OCCUPIED
    room: np.ndarray  # room type, -1 on walls
    obj: np.ndarray  # 0 = no object, k + 1 = object category k
    step: int = 0

    def __len__(self):
        return int(self.ys.shape[0])

    @staticmethod
    def empty(step=0):
        z = np.zeros(0, dtype=np.int64)
        return Packet(z, z.copy(), z.astype(np.uint8), z.astype(np.int8), z.astype(np.int16), step)

    @staticmethod
    def merge(packets, width):
        packets = [p for p in packets if len(p) > 0]
        if not packets:
            return Packet.empty()
        ys = np.concatenate([p.ys for p in packets])
        xs = np.concatenate([p.xs for p in packets])
        flat = ys * width + xs
        # keep the most recent value of every cell
        _, last = np.unique(flat[::-1], return_index=True)
        last = len(flat) - 1 - last
        cat = lambda name: np.concatenate([getattr(p, name) for p in packets])[last]
        return Packet(ys[last], xs[last], cat('occ'), cat('room'), cat('obj'), max(p.step for p in packets))


class LocalBelief:
    def __init__(self, shape, origin_x, origin_y, cell_size):
        self.occ = np.full(shape, UNKNOWN, dtype=np.uint8)
        self.room = np.full(shape, -1, dtype=np.int8)
        self.obj = np.full(shape, -1, dtype=np.int16)  # -1 unknown, 0 nothing, k + 1 object k
        self.map_info = MapInfo(self.occ, origin_x, origin_y, cell_size)
        self.version = 0

    @property
    def shape(self):
        return self.occ.shape

    def fuse(self, packet):
        """Integrate a packet. Returns the number of cells that were unknown before."""
        if len(packet) == 0:
            return 0
        newly = int(np.sum(self.occ[packet.ys, packet.xs] == UNKNOWN))
        self.occ[packet.ys, packet.xs] = packet.occ
        self.room[packet.ys, packet.xs] = packet.room
        self.obj[packet.ys, packet.xs] = packet.obj
        self.version += 1
        return newly

    def known_free(self):
        return self.occ == FREE

    def target_cells(self, targets):
        """(ys, xs) of known cells that belong to one of the target categories."""
        if len(targets) == 0:
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
        mask = np.isin(self.obj, np.asarray(list(targets)) + 1)
        return np.nonzero(mask)
