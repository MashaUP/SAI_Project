"""
Semantic multi-robot simulator built on MARVEL's 2D maps.

The environment owns the ground truth only: occupancy (MARVEL map), the semantic layer (rooms,
room types, objects), the ground-truth node graph and the task (target categories). It does NOT
own the robots' maps: robots keep their own LocalBelief and only receive observation packets from
`sense()`. The union of everything sensed by the team is tracked here for metrics and for the
team terms of the reward (centralized training, decentralized execution).
"""
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage import io
from skimage.measure import block_reduce

from config import (CELL_SIZE, FREE, FRONTIER_CELL_SIZE, NODE_RESOLUTION, NUM_NODE_NEIGHBORS, OBJ_FN_PROB, OBJ_FP_PROB,
                    OCCUPIED, ROOM_LABEL_SHUFFLE, ROOM_NOISE_PROB, SUCCESS_DISTANCE, TARGETS_PER_EPISODE, UNKNOWN)
from semantic_marl.belief import Packet
from semantic_marl.semantics import N_OBJECTS, N_ROOM_TYPES, ROOM_INDEX, TARGET_CATEGORIES, generate_semantics
from semantic_marl.sensor import fov_raycast
from semantic_marl.utils import (MapInfo, check_collision_batch, coords_key, get_cell_position_from_coords,
                                 get_frontier_in_map, get_updating_node_coords, lattice_in_window)


def room_type_derangement(rng):
    """Map every room type to another one; corridors stay corridors. Used by ROOM_LABEL_SHUFFLE."""
    corridor = ROOM_INDEX['corridor']
    others = np.array([t for t in range(N_ROOM_TYPES) if t != corridor])
    while True:
        perm = rng.permutation(others)
        if not np.any(perm == others):
            break
    mapping = np.arange(N_ROOM_TYPES)
    mapping[others] = perm
    return mapping


def load_marvel_map(path):
    """MARVEL map loader: 500x500 png -> 250x250 grid (FREE / OCCUPIED) + start cell (x, y)."""
    gt = io.imread(path).astype(int)
    if gt.ndim == 3:
        gt = gt[..., 0]
    gt = block_reduce(gt, 2, np.min)
    start = np.array(np.nonzero(gt == 208))
    start_cell = np.array([start[1, 10], start[0, 10]])
    free = (gt > 150) | ((gt <= 80) & (gt >= 50))
    occupancy = np.where(free, FREE, OCCUPIED).astype(np.uint8)
    return occupancy, start_cell


class GroundTruthGraph:
    """Node lattice on the ground-truth map, used for success checks, optimal distances,
    reward shaping and the privileged critic."""

    def __init__(self, gt_info):
        self.gt_info = gt_info
        nodes = lattice_in_window(gt_info)
        cells = get_cell_position_from_coords(nodes, gt_info).reshape(-1, 2)
        keep = gt_info.map[cells[:, 1], cells[:, 0]] == FREE
        self.coords = nodes[keep].reshape(-1, 2)
        self.cells = cells[keep].reshape(-1, 2)
        self.index = {coords_key(c): i for i, c in enumerate(self.coords)}
        n = len(self.coords)
        self.adjacency = np.ones((n, n), dtype=np.int8)
        np.fill_diagonal(self.adjacency, 0)
        c = NUM_NODE_NEIGHBORS // 2
        offsets = [(i - c, j - c) for i in range(NUM_NODE_NEIGHBORS) for j in range(NUM_NODE_NEIGHBORS) if (i, j) != (c, c)]
        rows, cols, w = [], [], []
        for a, p in enumerate(self.coords):
            cand, idx = [], []
            for di, dj in offsets:
                q = np.around(p + np.array([di, dj]) * NODE_RESOLUTION, 1)
                b = self.index.get(coords_key(q))
                if b is not None and b > a:
                    cand.append(q)
                    idx.append(b)
            if not cand:
                continue
            blocked = check_collision_batch(p, np.array(cand), gt_info, blocking=(OCCUPIED,))
            for b, bl in zip(idx, blocked):
                if not bl:
                    d = np.linalg.norm(self.coords[a] - self.coords[b])
                    self.adjacency[a, b] = self.adjacency[b, a] = 0
                    rows += [a, b]
                    cols += [b, a]
                    w += [d, d]
        self.graph = csr_matrix((w, (rows, cols)), shape=(n, n))

    def __len__(self):
        return len(self.coords)

    def node_index(self, coords):
        i = self.index.get(coords_key(coords))
        if i is None:
            i = int(np.argmin(np.linalg.norm(self.coords - np.asarray(coords).reshape(1, 2), axis=1)))
        return i

    def distances_from(self, sources):
        sources = np.atleast_1d(np.asarray(sources, dtype=int))
        if sources.size == 0:
            return np.full(len(self), np.inf)
        return dijkstra(self.graph, directed=False, indices=sources, min_only=True)

    def goal_nodes_for_cells(self, ys, xs):
        """Nodes within SUCCESS_DISTANCE (with line of sight) of at least one of the given cells."""
        if len(ys) == 0:
            return np.zeros(0, dtype=int)
        cell_coords = np.stack((xs * CELL_SIZE + self.gt_info.map_origin_x, ys * CELL_SIZE + self.gt_info.map_origin_y), axis=1)
        center = cell_coords.mean(axis=0)
        spread = np.max(np.linalg.norm(cell_coords - center, axis=1))
        near_nodes = np.nonzero(np.linalg.norm(self.coords - center, axis=1) <= SUCCESS_DISTANCE + spread + 1e-6)[0]
        goals = []
        for i in near_nodes:
            p = self.coords[i]
            d = np.linalg.norm(cell_coords - p, axis=1)
            near = cell_coords[d <= SUCCESS_DISTANCE]
            if len(near) and not np.all(check_collision_batch(p, near, self.gt_info, blocking=(OCCUPIED,))):
                goals.append(i)
        return np.array(goals, dtype=int)


class SemanticEnv:
    def __init__(self, map_path, n_agents, fov, sensor_range, n_targets=TARGETS_PER_EPISODE, seed=None,
                 room_noise=ROOM_NOISE_PROB, obj_fn=OBJ_FN_PROB, obj_fp=OBJ_FP_PROB, room_shuffle=ROOM_LABEL_SHUFFLE):
        # independent random streams: the same seed gives the same building and the same target
        # whatever the team size or the planner
        seq = np.random.SeedSequence(seed)
        sem_seed, start_seed, target_seed, noise_seed = seq.spawn(4)
        shuffle_seed = seq.spawn(1)[0]  # spawned after the others, so they keep their values
        self.rng = np.random.default_rng(start_seed)
        self.target_rng = np.random.default_rng(target_seed)
        self.noise_rng = np.random.default_rng(noise_seed)
        # observed room type = room_map[true room type]; identity unless the labels are shuffled
        self.room_shuffle = bool(room_shuffle)
        self.room_map = room_type_derangement(np.random.default_rng(shuffle_seed)) if self.room_shuffle else np.arange(N_ROOM_TYPES)
        self.room_noise = float(room_noise)
        self.obj_fn = float(obj_fn)
        self.obj_fp = float(obj_fp)
        self.map_path = map_path
        self.map_name = os.path.splitext(os.path.basename(map_path))[0]
        self.n_agents = n_agents
        self.fov = fov
        self.sensor_range = sensor_range
        self.range_cells = sensor_range / CELL_SIZE

        self.ground_truth, start_cell = load_marvel_map(map_path)
        self.shape = self.ground_truth.shape
        self.origin_x = -np.round(start_cell[0] * CELL_SIZE, 1)
        self.origin_y = -np.round(start_cell[1] * CELL_SIZE, 1)
        self.gt_info = MapInfo(self.ground_truth, self.origin_x, self.origin_y, CELL_SIZE)
        self.semantics = generate_semantics(self.ground_truth == FREE, np.random.default_rng(sem_seed))
        self.gt_graph = GroundTruthGraph(self.gt_info)
        self._room_object_table = None

        # goal nodes of every instance
        self.instance_goals = [self.gt_graph.goal_nodes_for_cells(*inst['cells']) for inst in self.semantics.instances]

        # team knowledge (union of all packets), used for metrics and team rewards only
        self.team_occ = np.full(self.shape, UNKNOWN, dtype=np.uint8)
        self.team_info = MapInfo(self.team_occ, self.origin_x, self.origin_y, CELL_SIZE)

        # initial 360 deg scan from the start cell, shared by all robots (MARVEL does the same)
        self.initial_packet = self._packet_from_cells(*fov_raycast(start_cell, self.range_cells, 0, 360, self.ground_truth))
        self.mark_team(self.initial_packet)
        self.targets = self._select_targets(n_targets)
        init_info = MapInfo(np.where(self.team_occ == FREE, FREE, UNKNOWN).astype(np.uint8), self.origin_x, self.origin_y, CELL_SIZE)
        free_nodes = get_updating_node_coords(np.array([0.0, 0.0]), init_info)
        choice = self.rng.choice(free_nodes.shape[0], n_agents, replace=free_nodes.shape[0] < n_agents)
        self.start_locations = free_nodes[choice].astype(float)
        self.start_headings = self.rng.uniform(0, 360, size=n_agents)
        self.start_packets = [self.sense(loc, h) for loc, h in zip(self.start_locations, self.start_headings)]
        for p in self.start_packets:
            self.mark_team(p)

        self.target_goal_nodes = {}
        for t in self.targets:
            idx = [i for i, inst in enumerate(self.semantics.instances) if inst['category'] == t]
            goals = np.unique(np.concatenate([self.instance_goals[i] for i in idx])) if idx else np.zeros(0, dtype=int)
            self.target_goal_nodes[t] = goals.astype(int)
        self.goal_dist = {t: self.gt_graph.distances_from(g) for t, g in self.target_goal_nodes.items()}
        self.goal_keys = {t: {coords_key(self.gt_graph.coords[i]) for i in g} for t, g in self.target_goal_nodes.items()}
        self.seen_targets = set()
        self.reached_targets = set()
        self._update_seen_targets()
        self.team_frontiers = get_frontier_in_map(self.team_info)

    # ---------------------------------------------------------------------------------- sensing
    def _packet_from_cells(self, ys, xs, step=0):
        occ = self.ground_truth[ys, xs].copy()
        room = self.semantics.room_type[ys, xs].copy()
        gt_obj = self.semantics.object_map[ys, xs]
        obj = gt_obj.copy()
        if self.room_shuffle:
            labelled = room >= 0
            room[labelled] = self.room_map[room[labelled]]
        if len(ys) > 0:
            if self.room_noise > 0:
                free = np.nonzero(room >= 0)[0]
                flip = free[self.noise_rng.random(len(free)) < self.room_noise]
                if len(flip):
                    room[flip] = (room[flip] + self.noise_rng.integers(1, N_ROOM_TYPES, size=len(flip))) % N_ROOM_TYPES
            if self.obj_fn > 0:
                has_obj = np.nonzero(gt_obj > 0)[0]
                miss = has_obj[self.noise_rng.random(len(has_obj)) < self.obj_fn]
                obj[miss] = 0
            if self.obj_fp > 0:
                empty_free = np.nonzero((occ == FREE) & (gt_obj == 0))[0]
                spurious = empty_free[self.noise_rng.random(len(empty_free)) < self.obj_fp]
                if len(spurious):
                    obj[spurious] = self.noise_rng.integers(1, N_OBJECTS + 1, size=len(spurious))
        return Packet(ys=ys, xs=xs, occ=occ, room=room, obj=obj, step=step)

    def _room_table(self):
        if self._room_object_table is None:
            table = np.zeros((int(self.semantics.room_id.max()) + 1, N_OBJECTS), dtype=bool)
            for inst in self.semantics.instances:
                table[inst['room'], inst['category']] = True
            self._room_object_table = table
        return self._room_object_table

    def room_objects(self, cells):
        """(n, N_OBJECTS) bool: object categories present in the ground-truth room of each (x, y) cell.
        Privileged: critic input and auxiliary-loss labels, never an agent observation."""
        table = self._room_table()
        cells = np.asarray(cells, dtype=int).reshape(-1, 2)
        room = self.semantics.room_id[cells[:, 1], cells[:, 0]]
        out = np.zeros((len(cells), N_OBJECTS), dtype=bool)
        out[room >= 0] = table[room[room >= 0]]
        return out

    def in_target_room(self, ys, xs, targets):
        """Bool mask: the cell (row ys, column xs) lies in a ground-truth room that holds an instance of any category in
        `targets`. Privileged, reward only (--room-weight)."""
        ys, xs = np.asarray(ys, dtype=int), np.asarray(xs, dtype=int)
        out = np.zeros(ys.shape, dtype=bool)
        targets = list(targets)
        if not targets or not ys.size:
            return out
        room = self.semantics.room_id[ys, xs]
        ok = room >= 0
        out[ok] = self._room_table()[room[ok]][:, targets].any(axis=1)
        return out

    def team_novel(self, packet):
        """Mask (over packet cells) of cells the team has not seen yet."""
        return self.team_occ[packet.ys, packet.xs] == UNKNOWN

    def mark_team(self, packet):
        self.team_occ[packet.ys, packet.xs] = packet.occ

    def sense(self, location, heading, step=0):
        cell = get_cell_position_from_coords(location, self.gt_info)
        return self.sense_cell(cell, heading, step)

    def sense_cell(self, cell, heading, step=0):
        ys, xs = fov_raycast(cell, self.range_cells, heading, self.fov, self.ground_truth)
        return self._packet_from_cells(ys, xs, step)

    def team_frontier_reward(self):
        """MARVEL team reward: number of team frontiers observed since the last call (normalized)."""
        new = get_frontier_in_map(self.team_info)
        delta = len(self.team_frontiers) if len(new) == 0 else len(self.team_frontiers - new)
        self.team_frontiers = new
        return delta / (self.sensor_range * 3.14 // FRONTIER_CELL_SIZE)

    # ---------------------------------------------------------------------------------- task
    def _select_targets(self, n_targets):
        """Pick target categories that exist, are reachable and are not visible in the initial scan."""
        visible = set(np.unique(self.semantics.object_map[self.team_occ != UNKNOWN]) - 1) - {-1}
        candidates = []
        for t in TARGET_CATEGORIES:
            idx = [i for i, inst in enumerate(self.semantics.instances) if inst['category'] == t]
            if any(len(self.instance_goals[i]) > 0 for i in idx):
                candidates.append(t)
        hidden = [t for t in candidates if t not in visible]
        pool = hidden if len(hidden) >= n_targets else candidates
        if len(pool) == 0:
            raise RuntimeError(f'No valid target in map {self.map_path}')
        return [int(t) for t in self.target_rng.choice(pool, size=min(n_targets, len(pool)), replace=False)]

    def _update_seen_targets(self):
        known = self.team_occ != UNKNOWN
        for t in self.targets:
            if t not in self.seen_targets and np.any(known & (self.semantics.object_map == t + 1)):
                self.seen_targets.add(t)

    def update_task(self, robot_locations, success_mode='reach'):
        """Update seen / reached targets. Returns (newly seen, newly reached) sets."""
        before_seen = set(self.seen_targets)
        self._update_seen_targets()
        newly_seen = self.seen_targets - before_seen
        newly_reached = set()
        for t in self.targets:
            if t in self.reached_targets:
                continue
            if success_mode == 'see':
                hit = t in self.seen_targets
            else:
                hit = any(coords_key(loc) in self.goal_keys[t] for loc in robot_locations)
            if hit:
                self.reached_targets.add(t)
                newly_reached.add(t)
        return newly_seen, newly_reached

    @property
    def remaining_targets(self):
        return [t for t in self.targets if t not in self.reached_targets]

    @property
    def done(self):
        return len(self.remaining_targets) == 0

    def distance_to_goal(self, location, targets=None):
        """Ground-truth graph distance (m) from a node to the closest goal node of the given targets."""
        targets = self.remaining_targets if targets is None else targets
        if not targets:
            return 0.0
        i = self.gt_graph.node_index(location)
        return float(min(self.goal_dist[t][i] for t in targets))

    def optimal_distance(self):
        """min over robots of the shortest path from its start to a goal (single target), used for SPL."""
        return float(min(self.distance_to_goal(loc, self.targets) for loc in self.start_locations))

    def explored_rate(self):
        return float(np.sum(self.team_occ == FREE) / np.sum(self.ground_truth == FREE))
