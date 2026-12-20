"""
Privileged observation for the centralized critic (training only, CTDE).

Same idea as MARVEL's ground-truth critic: the critic sees the agent's explored graph PLUS every
unexplored ground-truth node. On top of MARVEL's features it also receives privileged semantics:
the true room type of every node, the true goal nodes of the remaining targets and a guidepost
along the true shortest path to the closest goal. The explored nodes come first, in the same order
as in the policy observation, so node indices (current node, neighbours, other agents) are shared
between actor and critic.
"""
import numpy as np

from config import FRONTIER_CELL_SIZE, NUM_ANGLES_BIN, USE_E2E_FEATURES, USE_PRIOR_FEATURES, USE_ROOM_FEATURES
from semantic_marl.agent import COL, NODE_INPUT_DIM
from semantic_marl.semantics import relevance_of_room_types


def build_privileged_observation(agent, obs, aux, env, true_locations):
    gt = env.gt_graph
    keys = aux['keys']
    belief_gt_idx = np.array([gt.index[k] for k in keys], dtype=int)
    explored = np.zeros(len(gt), dtype=bool)
    explored[belief_gt_idx] = True
    order = np.concatenate([belief_gt_idx, np.where(~explored)[0]])
    nb, n = len(keys), len(order)

    coords = gt.coords[order]
    cur = obs['current_index']
    rel = (coords - coords[cur]) / agent.updating_map_size / 2
    targets = env.remaining_targets

    x = np.zeros((n, NODE_INPUT_DIM + 1), dtype=np.float32)
    x[:nb, :NODE_INPUT_DIM] = obs['node_inputs']
    x[:, COL['dx']] = rel[:, 0]
    x[:, COL['dy']] = rel[:, 1]
    x[nb:, COL['utility']] = -(agent.sensor_range * 3.14 // FRONTIER_CELL_SIZE) / agent.utility_norm  # MARVEL value
    x[nb:, COL['best_angle']] = -1.0
    x[nb:, COL['targets']] = obs['node_inputs'][0, COL['targets']]
    x[nb:, COL['target_known']] = obs['node_inputs'][0, COL['target_known']]

    # true positions of all robots
    occupancy = np.zeros(n, dtype=np.float32)
    pos = {gi: i for i, gi in enumerate(order)}
    for j, loc in enumerate(true_locations):
        occupancy[pos[gt.node_index(loc)]] = 1
    occupancy[cur] = -1
    x[:, COL['occupancy']] = occupancy

    # privileged semantics
    room = env.semantics.room_type[gt.cells[order, 1], gt.cells[order, 0]].astype(int)
    x[:, COL['room']] = 0
    if USE_ROOM_FEATURES:
        x[np.arange(n), COL['room'].start + room] = 1
    if USE_PRIOR_FEATURES and not USE_E2E_FEATURES:
        x[:, COL['relevance']] = relevance_of_room_types(room, targets)
    if USE_E2E_FEATURES:
        # what the policy can only learn to guess: the objects actually in the room of every node (frontier_rooms of
        # unexplored nodes stays 0, like utility)
        x[:, COL['objects_seen']] = env.room_objects(gt.cells[order])
    goal = np.zeros(n, dtype=np.float32)
    goal_gt = set()
    for t in targets:
        goal_gt |= set(env.target_goal_nodes[t].tolist())
    for gi in goal_gt:
        goal[pos[gi]] = 1
    x[:, COL['goal']] = goal

    # guidepost along the true shortest path to the closest goal node
    guidepost = np.zeros(n, dtype=np.float32)
    if goal_gt:
        from scipy.sparse.csgraph import dijkstra
        src = gt.node_index(agent.location)
        dist, pred = dijkstra(gt.graph, directed=False, indices=src, return_predecessors=True)
        goals = np.array(sorted(goal_gt))
        g = goals[np.argmin(dist[goals])]
        if np.isfinite(dist[g]):
            node = g
            path = [g]
            while pred[node] >= 0:
                node = pred[node]
                path.append(node)
            path = path[::-1]
            for gi in (path[1:] if len(path) > 1 else path):
                guidepost[pos[gi]] = 1
    x[:, COL['guidepost']] = guidepost
    x[:nb, -1] = 1.0  # explored flag

    fdist = np.zeros((n, NUM_ANGLES_BIN), dtype=np.float32)
    fdist[:nb] = obs['frontier_distribution']
    hvis = np.zeros((n, NUM_ANGLES_BIN), dtype=np.float32)
    hvis[:nb] = obs['heading_visited']
    return {
        'node_inputs': x,
        'edge_mask': gt.adjacency[np.ix_(order, order)],
        'current_index': cur,
        'current_edge': obs['current_edge'],
        'edge_padding_mask': obs['edge_padding_mask'],
        'frontier_distribution': fdist,
        'heading_visited': hvis,
    }


def agent_indices_in_own_graph(agent, locations):
    """Indices, in this agent's graph, of the nodes of the given locations (nearest node fallback)."""
    return [agent.nm.node_index(loc) for loc in locations]
