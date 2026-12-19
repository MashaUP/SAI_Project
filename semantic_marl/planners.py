"""
Planners: the learned policy and two decentralized heuristic baselines.

All planners use exactly the same inputs (the agent's own observation, built from its local map
and the messages it received) and return the same kind of action as the policy: a neighbouring
graph node plus one of its candidate headings. This makes the comparison fair and lets the
baselines double as a sanity check of the simulator.

* NearestFrontierPlanner: classic multi-robot frontier exploration (Yamauchi 1998). Go to the
  closest goal node if a target is known, otherwise to the closest frontier node that is not
  already claimed by a teammate (claims travel in the map messages).
* SemanticFrontierPlanner: same structure, but frontier nodes are ranked by semantic utility
  (frontiers weighted by P(target | room type)) divided by path cost. It is a simple version of the
  "semantic frontier" idea used by SemExp / L3MVN / ESC-like methods.
* UtilityFrontierPlanner: the semantic frontier planner with the prior switched off (plain utility
  over path cost). The gap between the two is what the room/object prior is worth to the heuristic.
* ExpectedSemanticFrontierPlanner: the semantic frontier planner where corridor and unknown frontier
  cells are worth the prior expected in an unseen room instead of 0, so the robot leaves a room of the
  wrong type for the unknown (looking for a toilet, it does not finish exploring the living room).
"""
import numpy as np

from config import NUM_ANGLES_BIN, NUM_HEADING_CANDIDATES, SENSOR_RANGE, VELOCITY, YAW_RATE
from semantic_marl.motion import compute_allowable_heading
from semantic_marl.semantics import relevance_with_unknown
from semantic_marl.utils import coords_key

CLAIM_RADIUS = SENSOR_RANGE  # meters, a frontier node this close to a teammate's goal is considered claimed
MAX_FAILED_VISITS = 2  # a frontier goal reached this many times without being cleared is dropped


class PolicyPlanner:
    name = 'policy'

    def __init__(self, policy_net, greedy=False):
        self.net = policy_net
        self.greedy = greedy

    def act(self, agent, obs, aux):
        return agent.select_action(self.net, obs, aux, greedy=self.greedy)


class _FrontierPlanner:
    name = 'frontier'

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()

    def score(self, aux, candidates):
        raise NotImplementedError

    def choose_goal(self, agent, aux):
        dist = aux['dist']
        reachable = np.isfinite(dist)
        goal = aux['goal'] > 0
        if np.any(goal & reachable):
            cand = np.where(goal & reachable)[0]
            return int(cand[np.argmin(dist[cand])])
        cand = np.where(reachable & (aux['utility'] > 0) & (dist > 0))[0]
        failed = agent.__dict__.setdefault('failed_goals', {})
        if failed:
            keep = np.array([failed.get(aux['keys'][i], 0) < MAX_FAILED_VISITS for i in cand], dtype=bool)
            cand = cand[keep]
        if len(cand) == 0:
            return None
        coords = aux['coords']
        claims = [info.get('goal') for j, info in agent.teammates.items() if info.get('goal') is not None and j < agent.id]
        if claims:
            claims = np.array(claims)
            free = np.min(np.linalg.norm(coords[cand][:, None, :] - claims[None, :, :], axis=2), axis=1) > CLAIM_RADIUS
            if np.any(free):
                cand = cand[free]
        scores = self.score(aux, cand)
        return int(cand[np.argmax(scores)])

    def _register_visit(self, agent, aux):
        """Standing on the previous goal while it still has frontiers counts as a failed visit."""
        goal = agent.long_term_goal
        if goal is None or coords_key(goal) != coords_key(agent.location):
            return
        node = agent.nm.find(goal)
        if node is not None and node.utility > 0:
            failed = agent.__dict__.setdefault('failed_goals', {})
            failed[coords_key(goal)] = failed.get(coords_key(goal), 0) + 1

    def _best_heading(self, agent, obs, aux, w):
        """Among the candidate headings of neighbour w, pick the one that, once the yaw-rate limit
        is applied, keeps most of that node's frontiers inside the field of view."""
        node_index = int(obs['current_edge'][w])
        node = agent.nm.nodes[aux['keys'][node_index]]
        target = aux['coords'][node_index]
        if node.utility <= 0 or not node.observable_frontiers:
            return 0
        f = np.array(list(node.observable_frontiers))
        ang = np.degrees(np.arctan2(f[:, 1] - target[1], f[:, 0] - target[0]) % (2 * np.pi))
        best, best_c = -1, 0
        for c in range(NUM_HEADING_CANDIDATES):
            desired = aux['heading_bins'][w, c] * (360 / NUM_ANGLES_BIN)
            final = compute_allowable_heading(agent.location, target, agent.heading, desired, VELOCITY, YAW_RATE)
            seen = int(np.sum(np.abs((ang - final + 180) % 360 - 180) <= agent.fov / 2))
            if seen > best:
                best, best_c = seen, c
        return best_c

    def act(self, agent, obs, aux):
        self._register_visit(agent, aux)
        target = self.choose_goal(agent, aux)
        neighbors = obs['current_edge']
        allowed = np.where(obs['edge_padding_mask'] == 0)[0]
        if target is None or target == aux['current']:
            w = int(self.rng.choice(allowed))
            agent.long_term_goal = None
        else:
            agent.long_term_goal = aux['coords'][target].copy()
            path = agent.nm.path_to(aux['pred'], target)
            nxt = path[1] if len(path) > 1 else path[0]
            pos = np.where(neighbors == nxt)[0]
            w = int(pos[0]) if len(pos) and obs['edge_padding_mask'][pos[0]] == 0 else int(self.rng.choice(allowed))
        action = w * NUM_HEADING_CANDIDATES + self._best_heading(agent, obs, aux, w)
        return agent.decode_action(action, obs, aux)


class NearestFrontierPlanner(_FrontierPlanner):
    name = 'nearest'

    def score(self, aux, cand):
        return -aux['dist'][cand]


class SemanticFrontierPlanner(_FrontierPlanner):
    name = 'semantic'

    def __init__(self, rng=None, utility_weight=0.1, dist_offset=NUM_HEADING_CANDIDATES * 4.0):
        super().__init__(rng)
        self.utility_weight = utility_weight
        self.dist_offset = dist_offset

    def score(self, aux, cand):
        gain = aux['sem_utility'][cand] + self.utility_weight * aux['utility'][cand]
        return gain / (aux['dist'][cand] + self.dist_offset)


class UtilityFrontierPlanner(SemanticFrontierPlanner):
    name = 'utility'

    def score(self, aux, cand):
        # without the prior only the utility term of SemanticFrontierPlanner.score is left (its weight does not
        # change the ranking)
        return aux['utility'][cand] / (aux['dist'][cand] + self.dist_offset)


class ExpectedSemanticFrontierPlanner(SemanticFrontierPlanner):
    name = 'expected'

    def act(self, agent, obs, aux):
        nodes = [agent.nm.nodes[k] for k in aux['keys']]
        aux = dict(aux, sem_utility=agent.semantic_utility(nodes, agent.remaining_targets, relevance=relevance_with_unknown))
        return super().act(agent, obs, aux)


def make_planner(name, policy_net=None, greedy=True, rng=None):
    if name == 'policy':
        assert policy_net is not None
        return PolicyPlanner(policy_net, greedy)
    if name == 'nearest':
        return NearestFrontierPlanner(rng)
    if name == 'semantic':
        return SemanticFrontierPlanner(rng)
    if name == 'utility':
        return UtilityFrontierPlanner(rng)
    if name == 'expected':
        return ExpectedSemanticFrontierPlanner(rng)
    raise ValueError(name)
