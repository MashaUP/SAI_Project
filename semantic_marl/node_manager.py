"""
Exploration graph of ONE agent.

Ported from MARVEL (utils/node_manager.py, MIT license). The node logic (observable frontiers,
frontier distribution over 36 heading bins, best heading, visited headings, 5x5 lattice
neighbourhood) is unchanged. What changed:

* every agent owns its own NodeManager built from its own local map (decentralized execution),
  while MARVEL shares a single one among all robots;
* nodes live in an insertion-ordered dict, so node indices are stable over time;
* line-of-sight checks are vectorized and shortest paths use scipy (Dijkstra on a sparse graph)
  instead of pure-python loops, which matters because each agent now updates its graph around
  every teammate as well.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from config import FREE, MIN_UTILITY, NODE_RESOLUTION, NUM_ANGLES_BIN, NUM_NODE_NEIGHBORS, UNKNOWN, UTILITY_RANGE_FACTOR
from semantic_marl.utils import check_collision_batch, coords_key, get_cell_position_from_coords, get_updating_node_coords


def frontier_mask(map_info):
    """Boolean map of frontier cells (free with 2..7 unknown neighbours), used for fast lookups."""
    m = map_info.map
    unknown = np.pad((m == UNKNOWN).astype(np.int8), 1)
    h, w = m.shape
    n = (unknown[2:, 1:w + 1] + unknown[:h, 1:w + 1] + unknown[1:h + 1, 2:] + unknown[1:h + 1, :w]
         + unknown[:h, 2:] + unknown[2:, :w] + unknown[2:, 2:] + unknown[:h, :w])
    return (m == FREE) & (n > 1) & (n < 8)


def best_angle_from_distribution(distribution, fov, num_bins=NUM_ANGLES_BIN):
    half = int((fov / 360) * num_bins / 2)
    window = np.concatenate((distribution[-half:], distribution, distribution[:half])) if half > 0 else distribution
    idx = np.arange(num_bins) + half
    sums = np.sum(np.take(window, idx.reshape(-1, 1) + np.arange(-half, half + 1)), axis=1)
    return sums


class Node:
    def __init__(self, coords, fov, sensor_range):
        self.coords = np.asarray(coords, dtype=float)
        self.fov = fov
        self.sensor_range = sensor_range
        self.utility_range = UTILITY_RANGE_FACTOR * sensor_range
        self.utility = 0
        self.highest_utility_angle = -360
        self.frontiers_distribution = np.zeros(NUM_ANGLES_BIN)
        self.heading_visited = np.zeros(NUM_ANGLES_BIN)
        self.observable_frontiers = set()
        self.visited = 0
        self.neighbor_matrix = -np.ones((NUM_NODE_NEIGHBORS, NUM_NODE_NEIGHBORS))
        self.neighbor_list = [self.coords]
        self.need_update_neighbor = True

    # ------------------------------------------------------------------ frontiers
    def _add_visible(self, candidates, map_info):
        if len(candidates) == 0:
            return
        candidates = np.asarray(list(candidates), dtype=float).reshape(-1, 2)
        dist = np.linalg.norm(candidates - self.coords, axis=1)
        candidates = candidates[dist < self.utility_range]
        if len(candidates) == 0:
            return
        blocked = check_collision_batch(self.coords, candidates, map_info)
        for p in candidates[~blocked]:
            self.observable_frontiers.add((p[0], p[1]))

    def _refresh_statistics(self):
        self.utility = len(self.observable_frontiers)
        self.frontiers_distribution = np.zeros(NUM_ANGLES_BIN)
        if self.utility <= MIN_UTILITY:
            self.utility = 0
            self.observable_frontiers = set()
            self.highest_utility_angle = -360
            return False
        arr = np.array(list(self.observable_frontiers))
        angles = np.degrees(np.arctan2(arr[:, 1] - self.coords[1], arr[:, 0] - self.coords[0]) % (2 * np.pi))
        bins = (angles / 360 * NUM_ANGLES_BIN).astype(int) % NUM_ANGLES_BIN
        np.add.at(self.frontiers_distribution, bins, 1)
        if angles.shape[0] == 1:
            optimal = angles[0]
        else:
            optimal = np.argsort(-best_angle_from_distribution(self.frontiers_distribution, self.fov))[0] * (360 / NUM_ANGLES_BIN)
        self.highest_utility_angle = optimal % 360
        return True

    def initialize_observable_frontiers(self, frontiers, map_info):
        self._add_visible(frontiers, map_info)
        self._refresh_statistics()

    def update_observable_frontiers(self, frontiers, map_info, global_frontier_mask):
        if self.observable_frontiers:
            arr = np.array(list(self.observable_frontiers))
            cells = get_cell_position_from_coords(arr, map_info).reshape(-1, 2)
            still = global_frontier_mask[cells[:, 1], cells[:, 0]]
            self.observable_frontiers = {tuple(p) for p in arr[still]}
        new = frontiers - self.observable_frontiers
        self._add_visible(new, map_info)
        if not self._refresh_statistics():
            self.need_update_neighbor = False

    # ------------------------------------------------------------------ neighbours
    def update_neighbor_nodes(self, map_info, nodes):
        c = self.neighbor_matrix.shape[0] // 2
        cand, cand_ij = [], []
        for i in range(self.neighbor_matrix.shape[0]):
            for j in range(self.neighbor_matrix.shape[1]):
                if self.neighbor_matrix[i, j] != -1:
                    continue
                if i == c and j == c:
                    self.neighbor_matrix[i, j] = 1
                    continue
                nc = np.around(np.array([self.coords[0] + (i - c) * NODE_RESOLUTION,
                                         self.coords[1] + (j - c) * NODE_RESOLUTION]), 1)
                if coords_key(nc) in nodes:
                    cand.append(nc)
                    cand_ij.append((i, j))
        if cand:
            blocked = check_collision_batch(self.coords, np.array(cand), map_info)
            for nc, (i, j), b in zip(cand, cand_ij, blocked):
                if b:
                    continue
                other = nodes[coords_key(nc)]
                self.neighbor_matrix[i, j] = 1
                self.neighbor_list.append(nc)
                other.neighbor_matrix[c + (c - i), c + (c - j)] = 1
                other.neighbor_list.append(self.coords)
        if self.utility == 0:
            self.need_update_neighbor = False

    def set_visited(self, heading):
        self.visited = 1
        index = int(heading / 360 * NUM_ANGLES_BIN) % NUM_ANGLES_BIN
        fov_size = int((self.fov / 360) * NUM_ANGLES_BIN)
        bins = (index + np.arange(-(fov_size // 2), fov_size - fov_size // 2)) % NUM_ANGLES_BIN
        self.heading_visited[bins] = 1
        self.need_update_neighbor = False


class NodeManager:
    def __init__(self, fov, sensor_range):
        self.nodes = {}  # key -> Node, insertion ordered
        self.fov = fov
        self.sensor_range = sensor_range
        self._cache = None

    def __len__(self):
        return len(self.nodes)

    def find(self, coords):
        return self.nodes.get(coords_key(coords))

    def nearest_node(self, coords):
        if not self.nodes:
            return None
        keys = list(self.nodes.keys())
        arr = np.array(keys)
        i = int(np.argmin(np.linalg.norm(arr - np.asarray(coords).reshape(1, 2), axis=1)))
        return self.nodes[keys[i]]

    def update_graph(self, robot_location, frontiers, updating_map_info, map_info, global_frontier_mask):
        """Add new nodes and refresh utilities in the window around `robot_location` (MARVEL logic)."""
        node_coords = get_updating_node_coords(robot_location, updating_map_info)
        touched = []
        for coords in node_coords:
            key = coords_key(coords)
            node = self.nodes.get(key)
            if node is None:
                node = Node(np.array(key), self.fov, self.sensor_range)
                node.initialize_observable_frontiers(frontiers, map_info)
                self.nodes[key] = node
            elif node.utility != 0 and np.linalg.norm(node.coords - robot_location) <= 2 * self.sensor_range:
                node.update_observable_frontiers(frontiers, map_info, global_frontier_mask)
            touched.append(node)
        for node in touched:
            if node.need_update_neighbor and np.linalg.norm(node.coords - robot_location) < self.sensor_range + NODE_RESOLUTION:
                node.update_neighbor_nodes(map_info, self.nodes)
        self._cache = None

    # ------------------------------------------------------------------ graph arrays
    def graph_arrays(self):
        """Coordinates, adjacency mask (0 = edge, MARVEL convention) and sparse weighted graph."""
        if self._cache is not None:
            return self._cache
        keys = list(self.nodes.keys())
        index = {k: i for i, k in enumerate(keys)}
        coords = np.array(keys, dtype=float).reshape(-1, 2)
        n = len(keys)
        adjacency = np.ones((n, n), dtype=np.int8)
        rows, cols, w = [], [], []
        for i, k in enumerate(keys):
            for nb in self.nodes[k].neighbor_list:
                j = index.get(coords_key(nb))
                if j is None:
                    continue
                adjacency[i, j] = 0
                if i != j:
                    rows.append(i)
                    cols.append(j)
                    w.append(max(np.linalg.norm(coords[i] - coords[j]), 1e-3))
        graph = csr_matrix((w, (rows, cols)), shape=(n, n))
        self._cache = (keys, index, coords, adjacency, graph)
        return self._cache

    def node_index(self, coords):
        keys, index, coords_arr, _, _ = self.graph_arrays()
        i = index.get(coords_key(coords))
        if i is None:
            i = int(np.argmin(np.linalg.norm(coords_arr - np.asarray(coords).reshape(1, 2), axis=1)))
        return i

    def shortest_paths_from(self, source_index):
        _, _, _, _, graph = self.graph_arrays()
        dist, pred = dijkstra(graph, directed=False, indices=source_index, return_predecessors=True)
        return dist, pred

    @staticmethod
    def path_to(pred, target):
        path = [target]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        return path[::-1]
