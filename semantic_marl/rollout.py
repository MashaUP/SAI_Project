"""
Episode runner: decentralized execution loop, rewards, metrics and (optionally) training data.

One decision step, for every robot in parallel:

  1. MAP round     each robot broadcasts the cells it sensed since its last message + its pose;
                   every robot fuses what it received in its own local map
  2. GRAPH         each robot refreshes its own graph around its pose and around its teammates'
  3. OBSERVATION   each robot builds its own observation (local map + teammate poses)
  4. DECISION      each robot queries its own copy of the policy (or a baseline planner)
  5. INTENT round  robots exchange their chosen node and solve conflicts with a shared rule
  6. MOTION        robots fly to their nodes; the sensor fires NUM_SIM_STEPS times on the way and
                   the packets are fused in the robot's own map (and queued for the next MAP round)

The environment is only used for sensing (ground-truth packets), success checks and rewards.
"""

import numpy as np

from config import (CELL_SIZE, COMM_DELAY, FRONTIER_CELL_SIZE, COMM_DROP_PROB, COMM_RANGE, FOV, FREE, GIF_DIR, MAX_EPISODE_STEP, N_AGENTS,
                    NODE_RESOLUTION, NUM_ANGLES_BIN, NUM_HEADING_CANDIDATES, NUM_SIM_STEPS, OBJ_FN_PROB, OBJ_FP_PROB, ROOM_LABEL_SHUFFLE,
                    ROOM_NOISE_PROB, R_STEP, R_TARGET_REACHED, R_TARGET_SEEN, SEMANTIC_FUSION, SENSOR_RANGE,
                    SUCCESS_MODE, TARGETS_PER_EPISODE, UNKNOWN, USE_E2E_FEATURES, USE_PRIOR_FEATURES, VELOCITY, W_EXPLORE, W_PROGRESS, W_TARGET_ROOM, EXPLORE_OFF_WHEN_KNOWN, POTENTIAL_SHAPING, W_EXPLORE_IND_POTENTIAL, W_FRONTIER_POTENTIAL, GAMMA, W_SEMANTIC_IND,
                    W_SEMANTIC_TEAM, YAW_RATE)
from semantic_marl.agent import Agent
from semantic_marl.buffer import blend_reward, compress_obs
from semantic_marl.comm import CommChannel, resolve_conflicts
from semantic_marl.env import SemanticEnv
from semantic_marl.motion import compute_allowable_heading, smooth_heading_change
from semantic_marl.privileged import agent_indices_in_own_graph, build_privileged_observation
from semantic_marl.semantics import mean_relevance, relevance_of_room_types, relevance_with_unknown
from semantic_marl.utils import coords_key, get_cell_position_from_coords


def alternative_node(agent, location, coords, taken):
    """Free neighbour of the node at `location` that is closest to `coords` (the lost intent).

    Only graph neighbours are allowed: any other node may be behind a wall or be the robot's own node
    (robots always move). The tie-break must not depend on the local node order, otherwise two robots
    that run the rule on the same intents can reach different conclusions. If no neighbour is free the
    intended node is kept (the conflict is accepted).
    """
    node = agent.nm.find(location)
    if node is None:
        return coords
    own = coords_key(location)
    free = {}
    for c in node.neighbor_list:
        k = coords_key(c)
        if k != own and k not in taken:
            free[k] = np.asarray(c, dtype=float)
    if not free:
        return coords
    best = min(free, key=lambda k: (round(float(np.linalg.norm(np.asarray(k) - coords)), 3), k[0], k[1]))
    return free[best]


def final_heading_candidate(agent, obs, aux, node_coords, action, fallback):
    """Heading of candidate rank `action % 3` for `node_coords`, used when conflict resolution changed the
    node the policy chose (the chosen heading belongs to the old node)."""
    w = np.where(obs['current_edge'] == agent.nm.node_index(node_coords))[0]
    if len(w) == 0:
        return fallback
    return float(aux['heading_bins'][w[0], action % NUM_HEADING_CANDIDATES] * (360 / NUM_ANGLES_BIN))


def frontier_distance_potential(aux):
    """Local geodesic distance, in step-penalty units per graph spacing.

    Suspend the frontier signal when a reachable target is already known.
    A graph with no reachable frontier also has zero potential.
    """
    reachable = np.isfinite(aux['dist'])
    if np.any(reachable & (aux['goal'] > 0)):
        return 0.0
    candidates = reachable & (aux['utility'] > 0)
    if not candidates.any():
        return 0.0
    return -abs(R_STEP) * float(aux['dist'][candidates].min()) / NODE_RESOLUTION


class Episode:
    def __init__(self, map_path, planner, n_agents=N_AGENTS, fov=FOV, sensor_range=SENSOR_RANGE,
                 n_targets=TARGETS_PER_EPISODE, comm_range=COMM_RANGE, comm_drop=COMM_DROP_PROB, comm_delay=COMM_DELAY,
                 room_noise=ROOM_NOISE_PROB, obj_fn=OBJ_FN_PROB, obj_fp=OBJ_FP_PROB, semantic_fusion=SEMANTIC_FUSION,
                 success_mode=SUCCESS_MODE, max_steps=MAX_EPISODE_STEP, seed=None, collect=False, record=False,
                 gif_dir=GIF_DIR, device='cpu', episode_id=0, record_substeps=False, room_shuffle=ROOM_LABEL_SHUFFLE,
                 prior_weight=1.0, aux_labels=False, target_reward=R_TARGET_REACHED, room_weight=W_TARGET_ROOM,
                 explore_off_when_known=EXPLORE_OFF_WHEN_KNOWN, explore_weight=W_EXPLORE, potential_shaping=POTENTIAL_SHAPING, frontier_distance_shaping=False):
        self.env = SemanticEnv(map_path, n_agents, fov, sensor_range, n_targets=n_targets, seed=seed,
                               room_noise=room_noise, obj_fn=obj_fn, obj_fp=obj_fp, room_shuffle=room_shuffle)
        self.comm = CommChannel(n_agents, comm_range, comm_drop, comm_delay, rng=np.random.default_rng(None if seed is None else seed + 1))
        self.planner = planner
        self.n_agents = n_agents
        self.fov = fov
        self.sensor_range = sensor_range
        self.success_mode = success_mode
        self.max_steps = max_steps
        self.collect = collect
        self.record = record
        self.record_substeps = record_substeps
        self.gif_dir = gif_dir
        self.device = device
        self.episode_id = episode_id
        # --e2e: weight of the hand-written prior in the novel-area reward (train.py recomputes it at sampling time)
        self.e2e = bool(USE_E2E_FEATURES)
        self.prior_weight = prior_weight
        # --e2e reward fixes (defaults = the reward before them); train.py also recomputes the reward at sampling time
        self.target_reward = target_reward
        self.room_weight = room_weight
        self.explore_off_when_known = explore_off_when_known
        self.explore_weight = explore_weight
        # --potential-shaping: running totals of the shaped components (per robot, and for the team) before this step
        self.potential_shaping = potential_shaping
        self.frontier_distance_shaping = frontier_distance_shaping
        if frontier_distance_shaping and not (self.e2e and potential_shaping):
            raise ValueError("Frontier distance shaping requires e2e potential shaping")
        self._cum_ind = [np.zeros(3) for _ in range(n_agents)]  # prior, count, room (divided by sem_norm)
        self._cum_team = np.zeros(4)  # prior, count, room, frontier
        self.aux_labels = aux_labels  # store the objects of every node's true room in the transitions (auxiliary loss)
        self.agents = [Agent(i, n_agents, self.env, fov, sensor_range, device, semantic_fusion=semantic_fusion) for i in range(n_agents)]
        for i, a in enumerate(self.agents):
            a.reset(self.env.start_locations[i], self.env.start_headings[i], self.env.initial_packet, self.env.start_packets[i])
        self.sem_norm = np.pi * (sensor_range / CELL_SIZE) ** 2 * (fov / 360.0)
        self.frames = []
        self.metrics = {}

    # --------------------------------------------------------------------------------- helpers
    def true_locations(self):
        return [a.location.copy() for a in self.agents]

    def map_round_and_observe(self, step):
        """Steps 1-3 for every robot. Returns per-robot (obs, aux)."""
        positions = self.true_locations()
        messages = [a.make_map_message(step) for a in self.agents]
        for m in messages:
            self.comm.broadcast(m, positions)
        for a in self.agents:
            a.receive_map_messages(self.comm.receive(a.id, step, 'map'))
        out = []
        for a in self.agents:
            a.update_graph()
            out.append(a.build_observation())
        return out

    def intent_round(self, step, decisions, obs_aux):
        """Step 5: broadcast intended nodes, every robot solves conflicts locally.
        Returns the final node and the heading to use for every robot."""
        positions = self.true_locations()
        for a, d in zip(self.agents, decisions):
            self.comm.broadcast(a.make_intent_message(step, d[2], np.linalg.norm(d[2] - a.location)), positions)
        finals, headings = [], []
        for a, d, (obs, aux) in zip(self.agents, decisions, obs_aux):
            intents = {a.id: (d[2], float(np.linalg.norm(d[2] - a.location)), a.location)}
            for m in self.comm.receive(a.id, step, 'intent'):
                intents[m.sender] = (m.intent, m.intent_dist, m.location)
            alternative = lambda coords, taken, loc, agent=a: alternative_node(agent, loc, coords, taken)
            final = np.asarray(resolve_conflicts(a.id, a.location, intents, alternative), dtype=float)
            finals.append(final)
            same = coords_key(final) == coords_key(d[2])
            headings.append(d[3] if same else final_heading_candidate(a, obs, aux, final, d[0], d[3]))
        return finals, headings

    def relevance_sum(self, rooms, targets):
        """Reward weight of novel free cells with these room types (room-blind in the no-prior ablation)."""
        if USE_PRIOR_FEATURES:
            return float(relevance_of_room_types(rooms.astype(int), targets).sum())
        # no-prior ablation: plain novel area, rescaled so the reward keeps the same expected size
        return float(len(rooms)) * mean_relevance(targets)

    def execute(self, step, finals, headings):
        """Step 6. Returns per-robot dicts with the raw reward ingredients and the team's novel relevance
        (with --e2e: (prior-weighted sum, cell count, cells in a room of an unseen target) of the cells new to the team)."""
        info = [{} for _ in self.agents]
        cells_path, headings_path = [], []
        targets = self.env.remaining_targets
        # --room-weight: remaining targets nobody has seen yet, judged on the ground truth (reward only)
        unseen = [t for t in targets if t not in self.env.seen_targets] if self.e2e and self.room_weight else []
        for a, target, heading, inf in zip(self.agents, finals, headings, info):
            final_heading = compute_allowable_heading(a.location, target, a.heading, heading, VELOCITY, YAW_RATE)
            c0 = get_cell_position_from_coords(a.location, self.env.gt_info)
            c1 = get_cell_position_from_coords(target, self.env.gt_info)
            cells = np.round(np.linspace(c0, c1, NUM_SIM_STEPS + 1)[1:]).astype(int)
            cells_path.append(cells)
            headings_path.append(smooth_heading_change(a.heading, final_heading, NUM_SIM_STEPS))
            inf['final_heading'] = final_heading
            inf['novel_relevance'] = 0.0
            inf['novel_prior'], inf['novel_count'], inf['novel_room'] = 0.0, 0, 0
        team_relevance, team_count, team_room = 0.0, 0, 0
        width = self.env.shape[1]
        for l in range(NUM_SIM_STEPS):
            packets = [self.env.sense_cell(cells_path[q][l], headings_path[q][l], step) for q in range(self.n_agents)]
            # novelty is judged against the team map as it was before this sub-step, so that robots seeing the
            # same new cell are not ranked by index: each gets full individual credit, the team counts it once
            novel = [self.env.team_novel(p) & (p.occ == FREE) for p in packets]
            for q, (a, packet, nv) in enumerate(zip(self.agents, packets, novel)):
                self.env.mark_team(packet)
                a.observe(packet)
                if nv.any() and self.e2e:
                    info[q]['novel_prior'] += float(relevance_with_unknown(packet.room[nv].astype(int), targets).sum())
                    info[q]['novel_count'] += int(nv.sum())
                    if unseen:
                        info[q]['novel_room'] += int(self.env.in_target_room(packet.ys[nv], packet.xs[nv], unseen).sum())
                elif nv.any():
                    info[q]['novel_relevance'] += self.relevance_sum(packet.room[nv], targets)
            flat = np.concatenate([p.ys[nv] * width + p.xs[nv] for p, nv in zip(packets, novel)])
            if flat.size:
                rooms = np.concatenate([p.room[nv] for p, nv in zip(packets, novel)])
                unique_rooms = rooms[np.unique(flat, return_index=True)[1]]
                if self.e2e:
                    team_relevance += float(relevance_with_unknown(unique_rooms.astype(int), targets).sum())
                    team_count += len(unique_rooms)
                    if unseen:
                        in_room = np.concatenate([self.env.in_target_room(p.ys[nv], p.xs[nv], unseen)
                                                  for p, nv in zip(packets, novel)])
                        team_room += int(in_room[np.unique(flat, return_index=True)[1]].sum())
                else:
                    team_relevance += self.relevance_sum(unique_rooms, targets)
            if self.record and (self.record_substeps or l == NUM_SIM_STEPS - 1):
                self.frames.append(self.render(step, [cp[l] for cp in cells_path], [hp[l] for hp in headings_path]))
        for a, target, inf in zip(self.agents, finals, info):
            # MARVEL individual terms, evaluated on the robot's own graph before it is refreshed
            node = a.nm.find(target)
            utility_reward = 0.0
            if node is not None and node.observable_frontiers:
                f = np.array(list(node.observable_frontiers))
                ang = np.degrees(np.arctan2(f[:, 1] - node.coords[1], f[:, 0] - node.coords[0]) % (2 * np.pi))
                diff = (ang - inf['final_heading'] + 180) % 360 - 180
                utility_reward = np.sum(np.abs(diff) <= self.fov / 2) / ((2 * self.sensor_range * 3.14 // FRONTIER_CELL_SIZE) / (360 / self.fov))
            travel_angle = np.degrees(np.arctan2(target[1] - a.location[1], target[0] - a.location[0]) % (2 * np.pi))
            inf['explore_reward'] = float(utility_reward + np.cos(np.radians(inf['final_heading'] - travel_angle)))
            a.move_to(target, inf['final_heading'])
        return info, ((team_relevance, team_count, team_room) if self.e2e else team_relevance)

    # --------------------------------------------------------------------------------- main loop
    def run(self):
        env = self.env
        transitions = [[] for _ in self.agents]
        obs_aux = self.map_round_and_observe(0)
        first_seen_step = 0 if env.seen_targets else None
        reach_dist = None
        step = 0
        while True:
            gt_obs = None
            if self.collect:
                gt_obs = [build_privileged_observation(a, o, x, env, self.true_locations()) for a, (o, x) in zip(self.agents, obs_aux)]
            decisions = [self.planner.act(a, o, x) for a, (o, x) in zip(self.agents, obs_aux)]
            finals, headings = self.intent_round(step, decisions, obs_aux)

            seen_before = set(env.seen_targets)
            known_targets = [t for t in env.remaining_targets if t in seen_before]
            all_known = bool(known_targets) and len(known_targets) == len(env.remaining_targets)
            d_before = [env.distance_to_goal(a.location, known_targets) if known_targets else 0.0 for a in self.agents]
            cur_locs = self.true_locations()
            info, team_relevance = self.execute(step, finals, headings)
            newly_seen, newly_reached = env.update_task(self.true_locations(), self.success_mode)
            for t in newly_reached:
                # the robots that made the team succeed: standing on a goal node, or holding the target in their own
                # belief (right after execute only the sensing robots do, teammates get it in the next map round)
                if self.success_mode == 'see':
                    hit = [a for a in self.agents if a.belief.target_cells([t])[0].size]
                else:
                    hit = [a for a in self.agents if coords_key(a.location) in env.goal_keys[t]]
                for a in self.agents if self.success_mode == 'see' else hit:
                    a.reached.add(t)
                if reach_dist is None:
                    reach_dist = min(a.travel_dist for a in (hit or self.agents))
            if newly_seen and first_seen_step is None:
                first_seen_step = step + 1
            step += 1
            done = env.done
            timeout = step >= self.max_steps

            # rewards
            reward_parts = [None] * self.n_agents
            if self.e2e:
                rewards, reward_parts = self._e2e_rewards(info, d_before, known_targets, newly_seen, newly_reached,
                                                          team_relevance, all_known, done)
            else:
                team = (R_STEP + W_EXPLORE * env.team_frontier_reward()
                        + W_SEMANTIC_TEAM * team_relevance / self.sem_norm
                        + R_TARGET_SEEN * len(newly_seen) + self.target_reward * len(newly_reached))
                rewards = []
                for a, inf, db in zip(self.agents, info, d_before):
                    progress = self._progress(a, known_targets, db)
                    r = (W_EXPLORE * inf['explore_reward'] + W_SEMANTIC_IND * inf['novel_relevance'] / self.sem_norm
                         + W_PROGRESS * progress + team)
                    rewards.append(float(r))

            if not (done or timeout) or self.collect or (self.frontier_distance_shaping and not done):
                next_obs_aux = self.map_round_and_observe(step)
            if self.frontier_distance_shaping:
                for i, (_, aux) in enumerate(obs_aux):
                    before = frontier_distance_potential(aux)
                    after = 0.0 if done else frontier_distance_potential(next_obs_aux[i][1])
                    shaping = GAMMA * after - before
                    rewards[i] += shaping
                    # Distance shaping has a fixed weight, independent of replay's prior annealing.
                    reward_parts[i][0] += shaping
            if self.collect:
                for i, a in enumerate(self.agents):
                    labels = None
                    if self.aux_labels:
                        labels = env.room_objects(get_cell_position_from_coords(obs_aux[i][1]['coords'], env.gt_info).reshape(-1, 2))
                    transitions[i].append({
                        'obs': compress_obs(obs_aux[i][0], aux_labels=labels), 'gt': compress_obs(gt_obs[i]),
                        'action': int(decisions[i][0]), 'reward': rewards[i], 'done': int(done),
                        'agent_idx': agent_indices_in_own_graph(a, cur_locs),
                        'agent_next_idx': agent_indices_in_own_graph(a, finals),
                    })
                    if self.e2e:
                        transitions[i][-1]['reward_parts'] = reward_parts[i]
            if done or timeout:
                break
            obs_aux = next_obs_aux

        data = []
        if self.collect:
            data = self._finalize_transitions(transitions, next_obs_aux)
        else:
            self._flush_messages(step)
        self._compute_metrics(step, first_seen_step, reach_dist)
        if self.record and self.frames:
            from semantic_marl.utils import make_gif
            last_cells = [get_cell_position_from_coords(a.location, env.gt_info) for a in self.agents]
            final = self.render(step, last_cells, [a.heading for a in self.agents])
            self.frames += [final] * 4  # hold the final state for a moment
            tag = 'success' if env.done else 'fail'
            self.metrics['gif'] = make_gif(self.gif_dir, f'{self.episode_id}_{env.map_name}_{self.planner.name}_n{self.n_agents}_{tag}', self.frames)
        return self.metrics, data

    def _progress(self, agent, known_targets, d_before):
        """Individual progress term: graph distance reduction towards a known target, per node spacing."""
        if not known_targets:
            return 0.0
        d_after = self.env.distance_to_goal(agent.location, known_targets)
        if np.isfinite(d_after) and np.isfinite(d_before):
            return (d_before - d_after) / NODE_RESOLUTION
        return 0.0

    def _e2e_rewards(self, info, d_before, known_targets, newly_seen, newly_reached, team_novel, all_known=False, terminal=False):
        """--e2e rewards. The terms that train.py re-weights later (buffer.blend_reward) are kept apart: the novel-area
        terms (prior-weighted sum and plain cell count, individual and team) and the unweighted MARVEL exploration
        terms; `rest` is everything else. Once every remaining target has been seen, --explore-off-when-known zeroes
        all of them, so only the step penalty, the seen/reached bonuses and the progress towards the target remain."""
        if self.potential_shaping:
            return self._shaped_rewards(info, d_before, known_targets, newly_seen, newly_reached, team_novel, terminal)
        team_prior, team_count, team_room = team_novel
        off = self.explore_off_when_known and all_known
        rest_team = (R_STEP + R_TARGET_SEEN * len(newly_seen) + self.target_reward * len(newly_reached))
        team_explore = self.env.team_frontier_reward()
        rewards, parts = [], []
        for a, inf, db in zip(self.agents, info, d_before):
            rest = W_PROGRESS * self._progress(a, known_targets, db) + rest_team
            if off:
                p = [float(rest), 0.0, 0.0, 0.0, 0.0, 0.0]
            else:
                room = self.room_weight * (inf['novel_room'] + W_SEMANTIC_TEAM / W_SEMANTIC_IND * team_room) / self.sem_norm
                p = [float(rest + room), inf['novel_prior'] / self.sem_norm, inf['novel_count'] / self.sem_norm,
                     team_prior / self.sem_norm, team_count / self.sem_norm,
                     float(inf['explore_reward'] + team_explore)]
            parts.append(p)
            rewards.append(float(blend_reward(p, self.prior_weight, self.explore_weight)))
        return rewards, parts

    def _shaped_rewards(self, info, d_before, known_targets, newly_seen, newly_reached, team_novel, terminal):
        """--potential-shaping. Every novel-area, room and team frontier term c becomes F = gamma * c' - c (c = running total
        in the episode, before / after this step), and -c on the last step of a successful episode (Phi(terminal) = 0; a
        timeout is not terminal). The discounted sum of F over an episode is then 0, so the terms add no preference between
        episodes. The parts keep the layout of blend_reward, so the prior re-weighting at sampling stays exact (F is linear)."""
        norm = self.sem_norm
        team_inc = np.array([team_novel[0] / norm, team_novel[1] / norm, team_novel[2] / norm,
                             self.env.team_frontier_reward()])

        def shaped(before, inc):
            return -before if terminal else GAMMA * (before + inc) - before

        team_f = shaped(self._cum_team, team_inc)  # prior, count, room, frontier
        rest_team = R_STEP + R_TARGET_SEEN * len(newly_seen) + self.target_reward * len(newly_reached)
        rewards, parts = [], []
        for i, (a, inf, db) in enumerate(zip(self.agents, info, d_before)):
            ind_inc = np.array([inf['novel_prior'], inf['novel_count'], inf['novel_room']]) / norm
            ind_f = shaped(self._cum_ind[i], ind_inc)
            room = self.room_weight * (ind_f[2] + W_SEMANTIC_TEAM / W_SEMANTIC_IND * team_f[2])
            rest = (rest_team + W_PROGRESS * self._progress(a, known_targets, db)
                    + W_EXPLORE_IND_POTENTIAL * inf['explore_reward'] + W_FRONTIER_POTENTIAL * team_f[3] + room)
            p = [float(rest), float(ind_f[0]), float(ind_f[1]), float(team_f[0]), float(team_f[1]), 0.0]
            self._cum_ind[i] = self._cum_ind[i] + ind_inc
            parts.append(p)
            rewards.append(float(blend_reward(p, self.prior_weight, self.explore_weight)))
        self._cum_team = self._cum_team + team_inc
        return rewards, parts

    def _flush_messages(self, step):
        """Deliver the last observations so that end-of-episode map metrics are meaningful."""
        positions = self.true_locations()
        for a in self.agents:
            self.comm.broadcast(a.make_map_message(step), positions)
        for a in self.agents:
            a.receive_map_messages(self.comm.receive(a.id, step, 'map'))

    def _finalize_transitions(self, transitions, final_obs_aux):
        """Link every transition to the next one (next_obs, next indices). The last next state uses
        the final observation and the actions the policy would take there (not executed)."""
        final_gt = [compress_obs(build_privileged_observation(a, o, x, self.env, self.true_locations()))
                    for a, (o, x) in zip(self.agents, final_obs_aux)]
        final_dec = [self.planner.act(a, o, x) for a, (o, x) in zip(self.agents, final_obs_aux)]
        final_locs = self.true_locations()
        final_targets = [d[2] for d in final_dec]
        out = []
        for i, a in enumerate(self.agents):
            tr = transitions[i]
            final_obs = compress_obs(final_obs_aux[i][0])
            for t, x in enumerate(tr):
                if t + 1 < len(tr):
                    nxt = tr[t + 1]
                    x['next_obs'], x['next_gt'] = nxt['obs'], nxt['gt']
                    x['next_agent_idx'], x['next_agent_next_idx'] = nxt['agent_idx'], nxt['agent_next_idx']
                else:
                    x['next_obs'], x['next_gt'] = final_obs, final_gt[i]
                    x['next_agent_idx'] = agent_indices_in_own_graph(a, final_locs)
                    x['next_agent_next_idx'] = agent_indices_in_own_graph(a, final_targets)
                out.append(x)
        return out

    def _compute_metrics(self, steps, first_seen_step, reach_dist):
        env = self.env
        success = env.done
        l_opt = env.optimal_distance()
        makespan = max(a.travel_dist for a in self.agents)
        if reach_dist is None:
            reach_dist = makespan
        spl = float(success) * l_opt / max(l_opt, reach_dist, 1e-6)
        team_known = env.team_occ != UNKNOWN
        divergence = np.mean([np.sum(team_known & (a.belief.occ == UNKNOWN)) / max(np.sum(team_known), 1) for a in self.agents])
        self.metrics = {
            'success': float(success), 'steps': steps, 'makespan_dist': makespan,
            'total_dist': float(sum(a.travel_dist for a in self.agents)), 'reach_dist': reach_dist,
            'optimal_dist': l_opt, 'spl': spl,
            'first_seen_step': first_seen_step if first_seen_step is not None else np.nan,
            'explored_rate': env.explored_rate(), 'belief_divergence': float(divergence),
            'cells_sent': self.comm.stats['cells_sent'], 'messages_sent': self.comm.stats['messages_sent'],
            'map': env.map_name, 'targets': list(env.targets),
        }

    def render(self, step, cells, headings):
        from semantic_marl.plotting import render_frame
        return render_frame(self, step, cells, headings)
