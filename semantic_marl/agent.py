"""
Decentralized agent.

Each robot owns:
  * a LocalBelief (occupancy + room types + objects) filled with its own sensor packets and the
    packets broadcast by its teammates;
  * a NodeManager (exploration graph) built only from that local map;
  * the last known pose of every teammate (from their messages).

From these it builds its own policy observation and picks its own action: N identical copies of
the same policy run in parallel, one per robot, with no shared state at execution time.
"""
import warnings

import numpy as np
import torch

from config import (CELL_SIZE, FRONTIER_CELL_SIZE, NUM_ANGLES_BIN, NUM_HEADING_CANDIDATES, OBJ_FEATURE_RADIUS, SEMANTIC_FUSION,
                    SUCCESS_DISTANCE, USE_E2E_FEATURES, USE_PRIOR_FEATURES, USE_ROOM_FEATURES, updating_map_size)
from semantic_marl.belief import LocalBelief, Packet
from semantic_marl.comm import Message
from semantic_marl.node_manager import NodeManager, best_angle_from_distribution
from semantic_marl.semantics import N_OBJECTS, N_ROOM_TYPES, relevance_of_room_types
from semantic_marl.utils import MapInfo, check_collision_batch, coords_key, frontier_mask, get_cell_position_from_coords, get_frontier_in_map

BASE_FEATURES = 6  # MARVEL: dx, dy, utility, guidepost, occupancy, best heading
SEMANTIC_FEATURES = 3  # semantic utility, room relevance, goal flag
LEGACY_INPUT_DIM = BASE_FEATURES + SEMANTIC_FEATURES + N_ROOM_TYPES + N_OBJECTS + 1  # 30
E2E_FEATURES = (N_ROOM_TYPES + 1) + N_OBJECTS  # frontier cells per room type (+ unknown), object categories seen nearby
# --e2e appends columns, it never moves one: every old index stays valid and old checkpoints (30 columns) still load
NODE_INPUT_DIM = LEGACY_INPUT_DIM + (E2E_FEATURES if USE_E2E_FEATURES else 0)
# column layout, also used by the privileged critic observation and the baselines
COL = {'dx': 0, 'dy': 1, 'utility': 2, 'guidepost': 3, 'occupancy': 4, 'best_angle': 5, 'sem_utility': 6,
       'relevance': 7, 'goal': 8, 'room': slice(9, 9 + N_ROOM_TYPES),
       'targets': slice(9 + N_ROOM_TYPES, 9 + N_ROOM_TYPES + N_OBJECTS), 'target_known': LEGACY_INPUT_DIM - 1,
       'frontier_rooms': slice(LEGACY_INPUT_DIM, LEGACY_INPUT_DIM + N_ROOM_TYPES + 1),  # --e2e only
       'objects_seen': slice(LEGACY_INPUT_DIM + N_ROOM_TYPES + 1, LEGACY_INPUT_DIM + E2E_FEATURES)}  # --e2e only


def feature_flags():
    """Ablation switches that change the meaning of the node features (stored in checkpoints)."""
    return {'use_prior': bool(USE_PRIOR_FEATURES), 'use_room': bool(USE_ROOM_FEATURES), 'e2e': bool(USE_E2E_FEATURES)}


def check_feature_flags(ckpt, path, zeroed=()):
    """Refuse a checkpoint trained with other ablation switches: it would run without error on inputs it never saw.
    zeroed: features ('prior', 'room') deliberately switched off at test time (test-time ablation); the
    checkpoint is then expected to match the saved flags with those features off."""
    saved = ckpt.get('feature_flags')
    if saved is None:
        warnings.warn(f'{path} has no feature_flags, cannot check that USE_PRIOR_FEATURES / USE_ROOM_FEATURES match')
        return
    saved = {'e2e': False, **saved}  # checkpoints older than the e2e flag were trained without it
    expected = {k: bool(v) and k.replace('use_', '') not in zeroed for k, v in saved.items()}
    if expected != feature_flags():
        raise ValueError(f'{path} was trained with {saved} (test-time zeroed: {list(zeroed)}) but config.py has {feature_flags()}')


def heading_window(center_bin, fov):
    v = np.zeros(NUM_ANGLES_BIN, dtype=np.float32)
    half = int((fov / 360) * NUM_ANGLES_BIN / 2)
    v[(int(center_bin) + np.arange(-half, half + 1)) % NUM_ANGLES_BIN] = 1
    return v


def angle_to_bin(angle_deg):
    return int(round((angle_deg % 360) / 360 * NUM_ANGLES_BIN)) % NUM_ANGLES_BIN


class Agent:
    def __init__(self, agent_id, n_agents, env, fov, sensor_range, device='cpu', semantic_fusion=SEMANTIC_FUSION):
        self.id = agent_id
        self.n_agents = n_agents
        self.fov = fov
        self.sensor_range = sensor_range
        self.device = device
        self.belief = LocalBelief(env.shape, env.origin_x, env.origin_y, CELL_SIZE, use_fusion=semantic_fusion)
        self.nm = NodeManager(fov, sensor_range)
        self.updating_map_size = updating_map_size(sensor_range)
        self.utility_norm = 2 * sensor_range * 3.14 // FRONTIER_CELL_SIZE

        self.location = None
        self.heading = 0.0
        self.teammates = {}  # id -> {'location', 'heading', 'step'}
        self.pending = []  # own packets not yet broadcast
        self.update_locations = []  # where the graph must be refreshed (own + senders)
        self.task_targets = list(env.targets)  # the task is given to every robot at the start
        self.reached = set()
        self.travel_dist = 0.0
        self.trajectory = []
        self.long_term_goal = None  # used by the heuristic baselines only

    # ------------------------------------------------------------------ state
    def reset(self, location, heading, shared_packet, own_packet):
        self.location = np.asarray(location, dtype=float)
        self.heading = float(heading) % 360
        self.belief.fuse(shared_packet)
        self.observe(own_packet)
        self.update_locations = [self.location.copy()]
        self.trajectory = [self.location.copy()]

    @property
    def remaining_targets(self):
        return [t for t in self.task_targets if t not in self.reached]

    def observe(self, packet):
        self.belief.fuse(packet)
        self.pending.append(packet)

    def move_to(self, location, heading):
        location = np.asarray(location, dtype=float)
        self.travel_dist += float(np.linalg.norm(location - self.location))
        self.location = location
        self.heading = float(heading) % 360
        self.update_locations.append(location.copy())
        self.trajectory.append(location.copy())

    # ------------------------------------------------------------------ communication
    def make_map_message(self, step):
        packet = Packet.merge(self.pending, self.belief.shape[1])
        self.pending = []
        goal = None if self.long_term_goal is None else np.asarray(self.long_term_goal, dtype=float)
        return Message(sender=self.id, step=step, kind='map', location=self.location.copy(), heading=self.heading,
                       packet=packet, reached_targets=frozenset(self.reached), goal=goal)

    def receive_map_messages(self, messages):
        for m in messages:
            if m.packet is not None:
                self.belief.fuse(m.packet)
            last = self.teammates.get(m.sender)
            if last is None or m.step >= last['step']:
                self.teammates[m.sender] = {'location': np.asarray(m.location, dtype=float), 'heading': m.heading,
                                            'step': m.step, 'goal': m.goal}
            self.update_locations.append(np.asarray(m.location, dtype=float))
            self.reached |= set(m.reached_targets)

    def make_intent_message(self, step, coords, dist):
        return Message(sender=self.id, step=step, kind='intent', location=self.location.copy(), heading=self.heading,
                       intent=np.asarray(coords, dtype=float), intent_dist=float(dist))

    def known_robot_locations(self):
        locs = {self.id: self.location}
        for j, info in self.teammates.items():
            locs[j] = info['location']
        return locs

    # ------------------------------------------------------------------ graph
    def _updating_map(self, location):
        """Local window of the belief around `location` (same as MARVEL's get_updating_map)."""
        info = self.belief.map_info
        half = self.updating_map_size / 2
        min_x, min_y = info.map_origin_x, info.map_origin_y
        max_x = info.map_origin_x + CELL_SIZE * (info.map.shape[1] - 1)
        max_y = info.map_origin_y + CELL_SIZE * (info.map.shape[0] - 1)
        ox = max(location[0] - half, min_x)
        oy = max(location[1] - half, min_y)
        tx = min(location[0] + half, max_x)
        ty = min(location[1] + half, max_y)
        ox = np.round((ox // CELL_SIZE + 1) * CELL_SIZE, 1)
        oy = np.round((oy // CELL_SIZE + 1) * CELL_SIZE, 1)
        tx = np.round((tx // CELL_SIZE) * CELL_SIZE, 1)
        ty = np.round((ty // CELL_SIZE) * CELL_SIZE, 1)
        o = get_cell_position_from_coords(np.array([ox, oy]), info)
        t = get_cell_position_from_coords(np.array([tx, ty]), info)
        return MapInfo(info.map[o[1]:t[1] + 1, o[0]:t[0] + 1], ox, oy, CELL_SIZE)

    def update_graph(self):
        """Refresh the graph around every location where new information arrived."""
        if not self.update_locations:
            return
        fmask = frontier_mask(self.belief.map_info)
        seen = set()
        for loc in self.update_locations:
            key = coords_key(loc)
            if key in seen:
                continue
            seen.add(key)
            window = self._updating_map(loc)
            frontiers = get_frontier_in_map(window)
            self.nm.update_graph(np.asarray(loc), frontiers, window, self.belief.map_info, fmask)
        self.update_locations = []
        node = self.nm.find(self.location)
        if node is not None:
            node.set_visited(self.heading)
        for info in self.teammates.values():
            node = self.nm.find(info['location'])
            if node is not None:
                node.set_visited(info['heading'])

    # ------------------------------------------------------------------ observation
    def build_observation(self):
        """Policy observation built ONLY from this robot's local map and teammate messages."""
        targets = self.remaining_targets
        keys, index, coords, adjacency, graph = self.nm.graph_arrays()
        n = len(keys)
        nodes = [self.nm.nodes[k] for k in keys]
        cur = self.nm.node_index(self.location)
        dist, pred = self.nm.shortest_paths_from(cur)

        utility = np.array([nd.utility for nd in nodes], dtype=np.float32)
        fdist = np.array([nd.frontiers_distribution for nd in nodes], dtype=np.float32).reshape(n, NUM_ANGLES_BIN)
        hvisited = np.array([nd.heading_visited for nd in nodes], dtype=np.float32).reshape(n, NUM_ANGLES_BIN)
        best_angle = np.array([nd.highest_utility_angle for nd in nodes], dtype=np.float32)

        occupancy = np.zeros(n, dtype=np.float32)
        for j, loc in self.known_robot_locations().items():
            if j != self.id:
                occupancy[self.nm.node_index(loc)] = 1
        occupancy[cur] = -1

        # semantics of every node, read from the local map
        cells = get_cell_position_from_coords(coords, self.belief.map_info).reshape(-1, 2)
        room = self.belief.room[cells[:, 1], cells[:, 0]].astype(int)
        relevance = relevance_of_room_types(room, targets)
        sem_utility = self.semantic_utility(nodes, targets)

        goal = self._goal_flags(coords, targets)
        target_known = float(goal.any())

        # guidepost: path to the closest known goal node, otherwise to the closest frontier node (MARVEL)
        guide_target = None
        reachable = np.isfinite(dist)
        if goal.any() and np.any(reachable & (goal > 0)):
            cand = np.where(reachable & (goal > 0))[0]
            guide_target = int(cand[np.argmin(dist[cand])])
        else:
            cand = np.where(reachable & (utility > 0) & (dist > 0))[0]
            if len(cand):
                guide_target = int(cand[np.argmin(dist[cand])])
        guidepost = np.zeros(n, dtype=np.float32)
        path = [cur]
        if guide_target is not None:
            path = self.nm.path_to(pred, guide_target)
            guidepost[path[1:] if len(path) > 1 else path] = 1

        # assemble node features
        rel = (coords - coords[cur]) / self.updating_map_size / 2
        x = np.zeros((n, NODE_INPUT_DIM), dtype=np.float32)
        x[:, COL['dx']] = rel[:, 0]
        x[:, COL['dy']] = rel[:, 1]
        x[:, COL['utility']] = utility / self.utility_norm
        x[:, COL['guidepost']] = guidepost
        x[:, COL['occupancy']] = occupancy
        x[:, COL['best_angle']] = best_angle / 360
        if USE_PRIOR_FEATURES and not USE_E2E_FEATURES:
            x[:, COL['sem_utility']] = sem_utility / self.utility_norm
            x[:, COL['relevance']] = relevance
        if USE_E2E_FEATURES:  # raw observations only: what the robot saw, no hand-written table
            x[:, COL['frontier_rooms']] = self.frontier_room_counts(nodes) / self.utility_norm
            x[:, COL['objects_seen']] = self.objects_seen_near(coords)
        x[:, COL['goal']] = goal
        if USE_ROOM_FEATURES:
            known = room >= 0
            x[np.where(known)[0], COL['room'].start + room[known]] = 1
        for t in targets:
            x[:, COL['targets'].start + t] = 1
        x[:, COL['target_known']] = target_known

        neighbors = np.where(adjacency[cur] == 0)[0]
        edge_padding_mask = np.zeros(len(neighbors), dtype=np.int8)
        edge_padding_mask[np.where(neighbors == cur)[0]] = 1  # staying still is not an action (MARVEL)
        best_headings, heading_bins = self._heading_candidates(neighbors, nodes, coords, cur, path)

        obs = {
            'node_inputs': x,
            'edge_mask': adjacency.copy(),
            'current_index': int(cur),
            'current_edge': neighbors.astype(np.int64),
            'edge_padding_mask': edge_padding_mask,
            'frontier_distribution': fdist / (self.utility_norm / NUM_ANGLES_BIN),
            'heading_visited': hvisited,
            'neighbor_best_headings': best_headings,
        }
        aux = {'coords': coords, 'keys': keys, 'heading_bins': heading_bins, 'dist': dist, 'pred': pred,
               'utility': utility, 'sem_utility': sem_utility, 'relevance': relevance, 'goal': goal, 'room': room,
               'guide_target': guide_target, 'current': cur}
        return obs, aux

    def semantic_utility(self, nodes, targets, room_map=None, relevance=relevance_of_room_types):
        """Frontier cells observable from every node, each weighted by P(target | room type of that cell).
        room_map renames the room types (index = known type); used only by scripts/diagnose_semantics.py.
        relevance: the per-cell weight (planners.ExpectedSemanticFrontierPlanner passes relevance_with_unknown)."""
        sem_utility = np.zeros(len(nodes), dtype=np.float32)
        for i, nd in enumerate(nodes):
            if nd.utility > 0 and len(targets) > 0:
                f = np.array(list(nd.observable_frontiers))
                fc = get_cell_position_from_coords(f, self.belief.map_info).reshape(-1, 2)
                types = self.belief.room[fc[:, 1], fc[:, 0]].astype(int)
                if room_map is not None:
                    types = np.where(types >= 0, room_map[types], types)
                sem_utility[i] = relevance(types, targets).sum()
        return sem_utility

    def frontier_room_counts(self, nodes):
        """(n, N_ROOM_TYPES + 1): frontier cells observable from every node, counted per room type of the cell as
        this robot knows it; the last column holds cells of unknown type. Rows sum to the node's frontier count."""
        counts = np.zeros((len(nodes), N_ROOM_TYPES + 1), dtype=np.float32)
        sizes = [len(nd.observable_frontiers) for nd in nodes]
        if sum(sizes) == 0:
            return counts
        frontier_coords = np.array([f for nd in nodes for f in nd.observable_frontiers])
        cells = get_cell_position_from_coords(frontier_coords, self.belief.map_info).reshape(-1, 2)
        types = self.belief.room[cells[:, 1], cells[:, 0]].astype(int)
        types[types < 0] = N_ROOM_TYPES
        np.add.at(counts, (np.repeat(np.arange(len(nodes)), sizes), types), 1)
        return counts

    def objects_seen_near(self, coords):
        """(n, N_OBJECTS): 1 where this robot has observed a cell of that object category within OBJ_FEATURE_RADIUS
        of the node. Reads the robot's own belief only."""
        seen = np.zeros((len(coords), N_OBJECTS), dtype=np.float32)
        ys, xs = np.nonzero(self.belief.obj > 0)
        if len(ys) == 0:
            return seen
        info = self.belief.map_info
        cells = np.stack((xs * CELL_SIZE + info.map_origin_x, ys * CELL_SIZE + info.map_origin_y), axis=1)
        onehot = np.zeros((len(ys), N_OBJECTS), dtype=np.float32)
        onehot[np.arange(len(ys)), self.belief.obj[ys, xs].astype(int) - 1] = 1
        within = (((coords[:, None, :] - cells[None, :, :]) ** 2).sum(axis=2) <= OBJ_FEATURE_RADIUS ** 2).astype(np.float32)
        return (within @ onehot > 0).astype(np.float32)

    def _goal_flags(self, coords, targets):
        goal = np.zeros(len(coords), dtype=np.float32)
        tys, txs = self.belief.target_cells(targets)
        if len(tys) == 0:
            return goal
        info = self.belief.map_info
        tcoords = np.stack((txs * CELL_SIZE + info.map_origin_x, tys * CELL_SIZE + info.map_origin_y), axis=1)
        dmat = np.linalg.norm(coords[:, None, :] - tcoords[None, :, :], axis=2)
        for i in np.where(dmat.min(axis=1) <= SUCCESS_DISTANCE)[0]:
            p = coords[i]
            d = dmat[i]
            near = tcoords[d <= SUCCESS_DISTANCE]
            if len(near) and not np.all(check_collision_batch(p, near, info)):
                goal[i] = 1
        return goal

    def _heading_candidates(self, neighbors, nodes, coords, cur, path):
        """Top-3 headings for every neighbour (MARVEL's information-driven action pruning)."""
        k = len(neighbors)
        out = np.zeros((k, NUM_HEADING_CANDIDATES, NUM_ANGLES_BIN), dtype=np.float32)
        bins = np.zeros((k, NUM_HEADING_CANDIDATES), dtype=int)
        pos_in_path = {p: i for i, p in enumerate(path)}
        for a, j in enumerate(neighbors):
            nd = nodes[j]
            if nd.utility > 0:
                sums = best_angle_from_distribution(nd.frontiers_distribution, self.fov)
                top = np.argsort(-sums)[:NUM_HEADING_CANDIDATES]
            else:
                if j in pos_in_path and pos_in_path[j] + 1 < len(path):
                    nxt = coords[path[pos_in_path[j] + 1]]
                elif len(path) > 1:
                    nxt = coords[path[-1]]
                else:
                    nxt = coords[j] + (coords[j] - coords[cur])
                if np.allclose(nxt, coords[j]):
                    nxt = coords[j] + (coords[j] - coords[cur]) + 1e-3
                center = angle_to_bin(np.degrees(np.arctan2(nxt[1] - coords[j][1], nxt[0] - coords[j][0])))
                top = np.array([(center + i - NUM_HEADING_CANDIDATES // 2) % NUM_ANGLES_BIN for i in range(NUM_HEADING_CANDIDATES)])
            for c in range(NUM_HEADING_CANDIDATES):
                out[a, c] = heading_window(top[c], self.fov)
            bins[a] = top
        return out, bins

    # ------------------------------------------------------------------ acting
    def select_action(self, policy, obs, aux, greedy=False):
        from semantic_marl.buffer import collate_observations
        batch = collate_observations([obs], self.device)
        with torch.no_grad():
            logp = policy(*batch)
        if greedy:
            action = int(torch.argmax(logp, dim=1).item())
        else:
            action = int(torch.multinomial(logp.exp(), 1).item())
        return self.decode_action(action, obs, aux)

    def decode_action(self, action, obs, aux):
        w = action // NUM_HEADING_CANDIDATES
        h = action % NUM_HEADING_CANDIDATES
        node_index = int(obs['current_edge'][w])
        heading = aux['heading_bins'][w, h] * (360 / NUM_ANGLES_BIN)
        return action, node_index, aux['coords'][node_index].copy(), float(heading)
