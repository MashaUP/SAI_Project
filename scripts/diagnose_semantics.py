"""
Why does the policy use the semantics so little? Test-time diagnostics on trained checkpoints, no training.

  timing    For the policy and the frontier baselines on the same episodes: when the team first sees a cell of
            a room that holds the target and when it first sees the target. The room label can only steer the
            search in between. Also how informative the prior is in every episode, and the reward of each
            episode split into its terms (with the prior-weighted area terms also computed without the prior).
  inputs    At every decision of the policy (greedy, so the episodes are those of evaluate.py): how much the
            action distribution changes when one group of input features is shuffled across the nodes of the
            graph (permutation importance), when the room types are renamed (corridors kept), or when the
            target category is swapped for another one, both with consistent semantic features; and whether the
            candidate nodes differ at all in those features.
  knockout  Whole episodes with one group of features set to zero, paired with the normal evaluation run.
  report    Tables (results/diagnostics/report.md) and figures from the files written by the other commands.

    python scripts/diagnose_semantics.py timing   --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc
    python scripts/diagnose_semantics.py inputs   --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc
    python scripts/diagnose_semantics.py knockout --checkpoint runs/e1_pc/model/checkpoint.pth --tag e1_pc
    python scripts/diagnose_semantics.py report

Run from the repository root. Episodes are seeded like evaluate.py (map k uses seed k), ideal channel, 4 robots
unless --n-agents says otherwise; the numbers are comparable only with runs from the same platform.
"""
import argparse
import csv
import os
import re
import sys
from multiprocessing import get_all_start_methods, get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as C  # noqa: E402
import evaluate  # noqa: E402  (checkpoint switches and policy loading, no semantic_marl import at module level)

OUT = os.path.join('results', 'diagnostics')

# Input groups of the policy: node feature columns (COL names in agent.py) and per-node observation arrays
GROUPS = {
    'position': {'cols': ['dx', 'dy'], 'label': 'node position (dx, dy)'},
    'frontiers': {'cols': ['utility', 'best_angle'], 'fields': ['frontier_distribution'],
                  'label': 'frontier utility and directions'},
    'visited': {'fields': ['heading_visited'], 'label': 'headings already observed'},
    'guidepost': {'cols': ['guidepost'], 'label': 'guidepost (path to the nearest frontier or goal)'},
    'teammates': {'cols': ['occupancy'], 'label': 'teammate positions'},
    'prior': {'cols': ['sem_utility', 'relevance'], 'label': 'prior (semantic utility, relevance)'},
    'rooms': {'cols': ['room'], 'label': 'room type (one-hot, moved across the nodes)'},
    'goal': {'cols': ['goal', 'target_known'], 'label': 'target found (goal flags)'},
}
SWAP = 'target'  # not a column group: another target category, with semantic features recomputed for it
RELABEL = 'relabel'  # not a column group: room types renamed as in the shuffled-labels check, semantics recomputed
PLANNERS = ['policy', 'semantic', 'expected', 'utility', 'nearest']
KNOCKOUTS = ['guidepost', 'teammates', 'frontiers', 'visited', 'prior', 'rooms', 'prior+rooms']


def episodes(n_maps):
    """(map path, seed) as in evaluate.py: test maps sorted by number, map k seeded with k."""
    d = C.TEST_MAP_DIR
    maps = sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith('.png')),
                  key=lambda f: int(os.path.splitext(os.path.basename(f))[0]))
    return [(m, i + 1) for i, m in enumerate(maps[:n_maps])]


def column_index(names):
    from semantic_marl.agent import COL
    idx = []
    for n in names:
        c = COL[n]
        idx += list(range(c.start, c.stop)) if isinstance(c, slice) else [c]
    return np.array(idx, dtype=int)


def knock(obs, groups, mode, rng, cur):
    """Copy of `obs` with feature groups zeroed or shuffled across the nodes. The robot's own node keeps its
    values (it is also marked by current_index), and for teammates only their markers move or disappear."""
    out = dict(obs)
    x = obs['node_inputs'].copy()
    others = np.array([i for i in range(len(x)) if i != cur], dtype=int)
    perm = rng.permutation(others) if mode == 'shuffle' else None
    fields = {}
    for g in groups:
        cols = column_index(GROUPS[g].get('cols', []))
        if g == 'teammates':
            occ = x[:, cols[0]]  # a view: x changes with it
            if mode == 'zero':
                occ[occ > 0] = 0
            else:
                occ[others] = occ[perm]
        elif len(cols):
            if mode == 'zero':
                x[:, cols] = 0
            else:
                x[np.ix_(others, cols)] = x[np.ix_(perm, cols)]
        for f in GROUPS[g].get('fields', []):
            arr = fields.get(f, obs[f].copy())
            if mode == 'zero':
                arr[:] = 0
            else:
                arr[others] = arr[perm]
            fields[f] = arr
    out['node_inputs'] = x
    out.update(fields)
    return out


def swap_target(agent, obs, aux, rng):
    """The same observation for another target category: one-hot, relevance and semantic utility recomputed
    for it (the room labels and frontiers are unchanged). Only meaningful before the target is found."""
    from semantic_marl.agent import COL
    from semantic_marl.semantics import N_OBJECTS, relevance_of_room_types
    other = int(rng.choice([t for t in range(N_OBJECTS) if t not in agent.remaining_targets]))
    out = dict(obs)
    x = obs['node_inputs'].copy()
    x[:, COL['targets']] = 0
    x[:, COL['targets'].start + other] = 1
    if C.USE_PRIOR_FEATURES:
        nodes = [agent.nm.nodes[k] for k in aux['keys']]
        x[:, COL['sem_utility']] = agent.semantic_utility(nodes, [other]) / agent.utility_norm
        x[:, COL['relevance']] = relevance_of_room_types(aux['room'], [other])
    out['node_inputs'] = x
    return out


def relabel_rooms(agent, obs, aux, rng):
    """The same observation with the room types renamed: every type but corridor becomes another one (the
    shuffled-labels check of evaluate.py, applied to one decision), relevance and semantic utility recomputed for
    the new names. Corridors and the layout stay where they are, so only the identity of the rooms changes."""
    from semantic_marl.agent import COL
    from semantic_marl.env import room_type_derangement
    from semantic_marl.semantics import relevance_of_room_types
    m = room_type_derangement(rng)
    out = dict(obs)
    x = obs['node_inputs'].copy()
    rc = COL['room']
    x[:, rc.start + m] = obs['node_inputs'][:, rc]  # a node in a room of type t now reads type m[t]
    if C.USE_PRIOR_FEATURES:
        targets = agent.remaining_targets
        nodes = [agent.nm.nodes[k] for k in aux['keys']]
        room = aux['room']
        x[:, COL['sem_utility']] = agent.semantic_utility(nodes, targets, room_map=m) / agent.utility_norm
        x[:, COL['relevance']] = relevance_of_room_types(np.where(room >= 0, m[room], room), targets)
    out['node_inputs'] = x
    return out


def action_probs(net, obs_list):
    import torch
    from semantic_marl.buffer import collate_observations
    with torch.no_grad():
        return net(*collate_observations(obs_list, 'cpu')).exp().numpy()


class KnockoutPolicy:
    """Greedy policy that sees some feature groups set to zero."""
    name = 'policy'

    def __init__(self, net, groups):
        self.net, self.groups = net, groups

    def act(self, agent, obs, aux):
        p = action_probs(self.net, [knock(obs, self.groups, 'zero', None, aux['current'])])[0]
        return agent.decode_action(int(np.argmax(p)), obs, aux)


class InputProbe:
    """Greedy policy (same actions as evaluate.py) that also measures, at every decision, how its action
    distribution reacts to each shuffled feature group and to a swapped target."""
    name = 'policy'

    def __init__(self, net, seed, repeats, map_name):
        self.net, self.repeats, self.map = net, repeats, map_name
        self.rng = np.random.default_rng(seed)
        self.rows = []

    def act(self, agent, obs, aux):
        from semantic_marl.agent import COL
        cur = aux['current']
        search = obs['node_inputs'][0, COL['target_known']] == 0
        variants, labels = [obs], []
        for g in GROUPS:
            for _ in range(self.repeats):
                variants.append(knock(obs, [g], 'shuffle', self.rng, cur))
                labels.append(g)
        for _ in range(self.repeats):
            variants.append(relabel_rooms(agent, obs, aux, self.rng))
            labels.append(RELABEL)
        if search:
            for _ in range(self.repeats):
                variants.append(swap_target(agent, obs, aux, self.rng))
                labels.append(SWAP)
        p = action_probs(self.net, variants)
        a0 = int(np.argmax(p[0]))
        node0 = int(obs['current_edge'][a0 // C.NUM_HEADING_CANDIDATES])
        cand = obs['current_edge'][obs['edge_padding_mask'] == 0]
        su, rel, ut, room = aux['sem_utility'], aux['relevance'], aux['utility'], aux['room']
        row = {'map': self.map, 'robot': agent.id, 'decision': len(agent.trajectory) - 1, 'search': int(search),
               'n_candidates': len(cand), 'p_max': float(p[0].max()),
               'prior_differs': int(np.ptp(su[cand]) > 0 or np.ptp(rel[cand]) > 0),
               'rooms_differ': int(len(set(room[cand].tolist())) > 1),
               'utility_differs': int(np.ptp(ut[cand]) > 0),
               'relevant_frontier': int(np.any(su > 0)),
               'chosen_max_prior': int(su[node0] >= su[cand].max() - 1e-9),
               'chosen_max_utility': int(ut[node0] >= ut[cand].max() - 1e-9),
               'chosen_on_guidepost': int(obs['node_inputs'][node0, COL['guidepost']] > 0)}
        for g in dict.fromkeys(labels):
            ks = [i + 1 for i, lab in enumerate(labels) if lab == g]
            row[f'tv_{g}'] = float(np.mean([0.5 * np.abs(p[k] - p[0]).sum() for k in ks]))
            row[f'node_change_{g}'] = float(np.mean([
                int(obs['current_edge'][int(np.argmax(p[k])) // C.NUM_HEADING_CANDIDATES] != node0) for k in ks]))
        self.rows.append(row)
        return agent.decode_action(a0, obs, aux)


def target_room_stats(env):
    """How much the prior narrows the search in this episode (ground truth, for analysis only)."""
    from semantic_marl.semantics import OBJECT_ROOM_PRIOR
    sem = env.semantics
    t = env.targets[0]
    free = sem.room_id >= 0
    rooms = sorted({inst['room'] for inst in sem.instances if inst['category'] == t})
    target_area = np.isin(sem.room_id, rooms) & free
    prior = np.where(free, OBJECT_ROOM_PRIOR[np.clip(sem.room_type, 0, None), t], 0.0)
    return {'target': t, 'instances': sum(inst['category'] == t for inst in sem.instances), 'target_rooms': len(rooms),
            'target_room_area': float(target_area.sum() / free.sum()),
            'likely_area': float(np.sum(prior >= 0.5) / free.sum()),
            'prior_of_target_room': float(max(OBJECT_ROOM_PRIOR[sem.room_type[target_area][0], t], 0) if rooms else 0),
            'mask': target_area}


def run_timing(job):
    """One episode with instruments: when the target's room and the target are first seen, how relevant the area
    explored until then is, and the reward terms of Episode.run (averaged over the robots, progress term left out),
    with the area terms also computed as in the no-prior ablation (plain novel area x mean relevance)."""
    from semantic_marl.planners import make_planner
    from semantic_marl.rollout import Episode
    from semantic_marl.semantics import mean_relevance, relevance_of_room_types
    planner_name, map_path, seed, n_agents, checkpoint, geometry = job
    planner_name, _, weight = planner_name.partition('@')  # semantic@w: another weight of the plain frontier count
    net = evaluate._load_policy(checkpoint) if planner_name == 'policy' else None
    planner = make_planner(planner_name, policy_net=net, greedy=True, rng=np.random.default_rng(seed))
    if weight:
        planner.utility_weight = float(weight)
    ep = Episode(map_path, planner, n_agents=n_agents, seed=seed, **geometry)
    env = ep.env
    stats = target_room_stats(env)
    mask = stats.pop('mask')
    free = env.ground_truth == C.FREE
    cell_relevance = relevance_of_room_types(env.semantics.room_type, env.targets)  # ground truth labels
    plain = mean_relevance(env.targets)
    known = lambda: env.team_occ != C.UNKNOWN
    room_seen = [bool(np.any(mask & known()))]  # index k: after k decisions
    seen_relevance = []
    terms = dict.fromkeys(['explore_ind', 'explore_team', 'area_ind', 'area_team', 'area_ind_plain',
                           'area_team_plain'], 0.0)
    counts = {'ind': 0}

    update_task = env.update_task

    def update_task_logged(*a, **k):
        out = update_task(*a, **k)
        room_seen.append(bool(np.any(mask & known())))
        if env.seen_targets and not seen_relevance:
            seen_relevance.append(float(cell_relevance[known() & free].mean()))
        return out
    env.update_task = update_task_logged

    team_novel = env.team_novel

    def team_novel_logged(packet):
        novel = team_novel(packet)
        counts['ind'] += int(np.sum(novel & (packet.occ == C.FREE)))  # what the robot is credited for, as in execute
        return novel
    env.team_novel = team_novel_logged

    execute = ep.execute

    def execute_logged(step, finals, headings):
        before = known()
        counts['ind'] = 0
        info, team_relevance = execute(step, finals, headings)
        n = len(info)
        team_cells = int(np.sum(known() & ~before & free))
        terms['explore_ind'] += C.W_EXPLORE * np.mean([i['explore_reward'] for i in info])
        terms['area_ind'] += C.W_SEMANTIC_IND * sum(i['novel_relevance'] for i in info) / ep.sem_norm / n
        terms['area_team'] += C.W_SEMANTIC_TEAM * team_relevance / ep.sem_norm
        terms['area_ind_plain'] += C.W_SEMANTIC_IND * counts['ind'] * plain / ep.sem_norm / n
        terms['area_team_plain'] += C.W_SEMANTIC_TEAM * team_cells * plain / ep.sem_norm
        return info, team_relevance
    ep.execute = execute_logged

    frontier_reward = env.team_frontier_reward

    def frontier_reward_logged():
        value = frontier_reward()
        terms['explore_team'] += C.W_EXPLORE * value
        return value
    env.team_frontier_reward = frontier_reward_logged

    metrics, _ = ep.run()
    t_room = next((k for k, v in enumerate(room_seen) if v), np.nan)
    t_obj = metrics['first_seen_step']
    steps = metrics['steps']
    row = {'planner': planner_name, 'n_agents': n_agents, 'map': os.path.splitext(os.path.basename(map_path))[0],
           'success': metrics['success'], 'steps': steps, 'spl': metrics['spl'], 't_room': t_room, 't_obj': t_obj,
           'lead': t_obj - t_room if np.isfinite(t_room) and np.isfinite(t_obj) else np.nan,
           # mean relevance of the free area known when the target is first seen, over that of the whole building:
           # above 1 when the search went first where the prior points
           'explored_relevance': (seen_relevance[0] if seen_relevance else np.nan) / float(cell_relevance[free].mean()),
           'r_step': C.R_STEP * steps, 'r_seen': C.R_TARGET_SEEN * float(np.isfinite(t_obj)),
           'r_reached': C.R_TARGET_REACHED * metrics['success']}
    row.update(stats)
    row.update({f'r_{k}': v for k, v in terms.items()})
    return row


def run_inputs(job):
    from semantic_marl.rollout import Episode
    map_path, seed, n_agents, checkpoint, repeats, geometry = job
    name = os.path.splitext(os.path.basename(map_path))[0]
    probe = InputProbe(evaluate._load_policy(checkpoint), seed, repeats, name)
    metrics, _ = Episode(map_path, probe, n_agents=n_agents, seed=seed, **geometry).run()
    return probe.rows, {'map': name, 'steps': metrics['steps'], 'success': metrics['success']}


def run_knockout(job):
    from semantic_marl.rollout import Episode
    map_path, seed, n_agents, checkpoint, groups, geometry = job
    planner = KnockoutPolicy(evaluate._load_policy(checkpoint), groups)
    metrics, _ = Episode(map_path, planner, n_agents=n_agents, seed=seed, **geometry).run()
    metrics.update({'planner': 'policy', 'n_agents': n_agents, 'map': os.path.splitext(os.path.basename(map_path))[0],
                    'knockout': '+'.join(groups)})
    return metrics


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print(f'wrote {path} ({len(rows)} rows)')


def pool_map(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    # fork where the platform has it; Windows spawns, which is fine because every setting travels in the job or in
    # environment variables (feature flags), never in module state patched by the parent
    method = 'fork' if 'fork' in get_all_start_methods() else None
    with get_context(method).Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=1)


def planner_ok(name):
    base, _, weight = name.partition('@')
    if not weight:
        return base in PLANNERS
    try:
        return base == 'semantic' and float(weight) >= 0
    except ValueError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['timing', 'inputs', 'knockout', 'report'])
    p.add_argument('--checkpoint', help='policy checkpoint (timing with planner policy, inputs, knockout)')
    p.add_argument('--tag', help='name of the run in the output files, e.g. e1_pc')
    p.add_argument('--planners', nargs='+', default=PLANNERS,
                   help=f'timing only, from {PLANNERS}; semantic@w runs the semantic planner with weight w of the plain '
                        'frontier count, score (semantic utility + w x utility) / path cost (default w = 0.1)')
    p.add_argument('--groups', nargs='+', default=KNOCKOUTS, help='knockout only; a+b zeroes both groups together')
    p.add_argument('--n-agents', type=int, default=4)
    p.add_argument('--sensor-range', type=float, default=C.SENSOR_RANGE, help='meters; a suffix _r<range> is added to the files')
    p.add_argument('--fov', type=float, default=C.FOV, help='degrees; a suffix _f<fov> is added to the files')
    p.add_argument('--n-maps', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3, help='inputs only: shuffles per group and decision')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()
    if args.command == 'report':
        return report()
    bad = [x for x in args.planners if not planner_ok(x)]
    if bad:
        raise SystemExit(f'unknown planners {bad}; choose from {PLANNERS} or semantic@<weight>')
    needs_policy = args.command != 'timing' or 'policy' in args.planners
    if needs_policy:
        if not (args.checkpoint and args.tag):
            raise SystemExit('--checkpoint and --tag are needed for the policy')
        print(f'{args.checkpoint}: feature flags {evaluate.apply_checkpoint_flags(args.checkpoint)}')
    eps = episodes(args.n_maps)
    geometry = {'sensor_range': args.sensor_range, 'fov': args.fov}
    n = args.n_agents
    suffix = (f'_r{args.sensor_range:g}' if args.sensor_range != C.SENSOR_RANGE else '') + \
             (f'_f{args.fov:g}' if args.fov != C.FOV else '')
    if args.command == 'timing':
        for planner in args.planners:
            rows = pool_map(run_timing, [(planner, m, s, n, args.checkpoint, geometry) for m, s in eps], args.workers)
            label = args.tag if planner == 'policy' else planner.replace('@', '_w')
            write_csv(os.path.join(OUT, f'timing_{label}_n{n}{suffix}.csv'), rows)
    elif args.command == 'inputs':
        out = pool_map(run_inputs, [(m, s, n, args.checkpoint, args.repeats, geometry) for m, s in eps], args.workers)
        write_csv(os.path.join(OUT, f'inputs_{args.tag}_n{n}{suffix}.csv'), [r for rows, _ in out for r in rows])
        write_csv(os.path.join(OUT, 'episodes', f'inputs_{args.tag}_n{n}{suffix}.csv'), [e for _, e in out])
    else:
        for g in args.groups:
            groups = g.split('+')
            unknown = [x for x in groups if x not in GROUPS]
            if unknown:
                raise SystemExit(f'unknown groups {unknown}; choose from {list(GROUPS)}')
            rows = pool_map(run_knockout, [(m, s, n, args.checkpoint, groups, geometry) for m, s in eps], args.workers)
            write_csv(os.path.join(OUT, f'knockout_{args.tag}_{g.replace("+", "_")}_n{n}{suffix}.csv'), rows)


# ------------------------------------------------------------------------------------------------- report

LABEL = {'policy': 'Learned policy', 'semantic': 'Semantic frontier', 'expected': 'Semantic frontier, unknown at the expected prior', 'utility': 'Utility frontier (no prior)',
         'nearest': 'Nearest frontier'}
SEARCH_COLUMNS = ['prior_differs', 'rooms_differ', 'utility_differs', 'relevant_frontier', 'chosen_on_guidepost',
                  'chosen_max_utility']


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def episodes_of(rows, planner=None, n=None):
    """{map: metrics} of the ideal-channel, noise-free episodes, the format of analyze.paired."""
    out = {}
    for r in rows:
        if (planner and r['planner'] != planner) or (n and int(r['n_agents']) != n):
            continue
        if r.get('comm_range', '') not in ('', 'None') or float(r.get('comm_drop') or 0) or float(r.get('room_noise') or 0) \
                or r.get('room_shuffle', 'False') == 'True':
            continue
        out[int(r['map'])] = {k: float(r[k]) for k in ('steps', 'spl', 'total_dist', 'success')}
    return out


def mean_of(eps, k='steps'):
    return float(np.mean([e[k] for e in eps.values()])) if eps else np.nan


def run_label(tag):
    import analyze as A
    return A.method(tag).label if tag in A.METHODS or A.known(tag) else tag


def report():
    import analyze as A
    tables, figs = A.Tables(OUT), A.Figures(OUT)
    md = ['# Why does the policy use the semantics so little?', '',
          'Test-time diagnostics on the trained checkpoints, written by `scripts/diagnose_semantics.py report`. '
          'Ideal channel, noise-free semantics, 100 test maps, same episodes for every planner.', '']
    found = sorted(f for f in os.listdir(OUT) if f.endswith('.csv')) if os.path.isdir(OUT) else []

    # 1. what the prior is worth to the hand-made semantic planner
    near = {n: episodes_of(load_csv('results/baselines.csv'), 'nearest', n) for n in (2, 4)}
    sem = {n: episodes_of(load_csv('results/baselines.csv'), 'semantic', n) for n in (2, 4)}
    near[8] = episodes_of(load_csv(os.path.join(OUT, 'baselines_nearest_n8.csv')), 'nearest', 8)
    sem[8] = episodes_of(load_csv('results/e1_pc_n8.csv'), 'semantic', 8)
    util = {n: episodes_of(load_csv(os.path.join(OUT, 'baselines_utility.csv')), 'utility', n) for n in (2, 4, 8)}
    cmp = {}
    for n in (2, 4, 8):
        if util[n] and sem[n]:
            cmp[('prior', n)] = A.paired(sem[n], util[n])
        if util[n] and near[n]:
            cmp[('utility', n)] = A.paired(util[n], near[n])
    keys = list(cmp)
    for k, p in zip(keys, A.holm([cmp[k]['steps']['p'] for k in keys]) if keys else []):
        cmp[k]['steps']['p_holm'] = p
    rows = []
    for n in (2, 4, 8):
        c, u = cmp.get(('prior', n)), cmp.get(('utility', n))
        rows.append([str(n), f'{mean_of(near[n]):.1f}' if near[n] else '-', f'{mean_of(util[n]):.1f}',
                     f'{mean_of(sem[n]):.1f}', A.f_diff(u['steps'], 1) if u else '-', A.f_p(u['steps']['p_holm']) if u else '',
                     A.f_diff(c['steps'], 1) if c else '-', A.f_p(c['steps']['p_holm']) if c else '',
                     A.f_diff(c['spl'], 3) if c else '-'])
    tables.write('diag_heuristics', 'What the prior is worth to the hand-made semantic planner',
                 ['Robots', 'Nearest\nsteps', 'Utility\nsteps', 'Semantic\nsteps', 'Δ steps utility\n- nearest [95% CI]',
                  'p', 'Δ steps semantic\n- utility [95% CI]', 'p', 'Δ SPL semantic\n- utility [95% CI]'], rows,
                 note='Utility frontier: the semantic frontier planner with the prior switched off (frontiers ranked by '
                      'utility over path cost). Paired over the same 100 episodes; p Holm-corrected over the six tests.')

    # 1b. the semantic planner with a weaker prior, at the training sensor range and at a shorter one
    timing_all = {}  # (label, range suffix) -> rows
    for f in found:
        m = re.fullmatch(r'timing_(.+)_n4((?:_r[0-9.]+)?)\.csv', f)
        if m:
            rows_t = load_csv(os.path.join(OUT, f))
            if rows_t:
                timing_all[(m.group(1), m.group(2))] = rows_t
    as_episodes = lambda rows_t: {int(r['map']): {'steps': float(r['steps']), 'spl': float(r['spl']), 'total_dist': 0.0,
                                                  'success': float(r['success'])} for r in rows_t}
    ranges = [r for r in ('', '_r5') if ('utility', r) in timing_all]
    weights = sorted({float(lab[len('semantic_w'):]) for lab, _ in timing_all if lab.startswith('semantic_w')}, reverse=True)
    if weights and ranges:
        cmp = {}
        variants = weights + [0.1]
        for r in ranges:
            for w in variants:
                rows_w = timing_all.get(('semantic' if w == 0.1 else f'semantic_w{w:g}', r))
                if rows_w:
                    cmp[(w, r)] = (as_episodes(rows_w), A.paired(as_episodes(rows_w), as_episodes(timing_all[('utility', r)])))
        keys = list(cmp)
        for k, p_adj in zip(keys, A.holm([cmp[k][1]['steps']['p'] for k in keys])):
            cmp[k][1]['steps']['p_holm'] = p_adj
        rows = [['utility only (w → ∞)'] + [x for r in ranges for x in
                                             (f'{mean_of(as_episodes(timing_all[("utility", r)])):.1f}', '-', '')]]
        for w in variants:
            row = [f'{w:g}' + (' (default)' if w == 0.1 else '')]
            for r in ranges:
                e, c = cmp.get((w, r), (None, None))
                row += [f'{mean_of(e):.1f}', A.f_diff(c['steps'], 1), A.f_p(c['steps']['p_holm'])] if c else ['-', '-', '']
            rows.append(row)
        rng_label = {'': f'{C.SENSOR_RANGE:g} m', '_r5': '5 m'}
        tables.write('diag_weights', 'The semantic frontier planner with a weaker prior, at two sensor ranges (4 robots)',
                     ['Weight w of the plain\nfrontier count'] + [h for r in ranges for h in
                                                                    (f'Steps\n{rng_label[r]}', f'Δ steps - utility\n{rng_label[r]} [95% CI]', 'p')],
                     rows, note='Score of a frontier node: (semantic utility + w x utility) / (path cost + offset), so every '
                                'frontier cell counts P(target | room type) + w. w = 0.1 is the baseline used everywhere else; '
                                'a larger w weakens the prior, and w → ∞ is the utility planner. Paired with the utility planner '
                                f'on the same 100 episodes at the same range (training and all other results: {C.SENSOR_RANGE:g} m); '
                                'p Holm-corrected over the table.')

    # 1c. the semantic planner that values the unknown (expected) against the utility planner: its own family
    if ranges and any(('expected', r) in timing_all for r in ranges):
        rng_label = {'': f'{C.SENSOR_RANGE:g} m', '_r5': '5 m'}
        rows, cmps = [], []
        for r in ranges:
            if ('expected', r) not in timing_all:
                continue
            e = as_episodes(timing_all[('expected', r)])
            c = A.paired(e, as_episodes(timing_all[('utility', r)]))
            semantic = as_episodes(timing_all[('semantic', r)]) if ('semantic', r) in timing_all else None
            cmps.append(c)
            rows.append([rng_label[r], f'{mean_of(as_episodes(timing_all[("utility", r)])):.1f}',
                         f'{mean_of(semantic):.1f}' if semantic else '-', f'{mean_of(e):.1f}', A.f_diff(c['steps'], 1),
                         A.f_diff(c['spl'], 3)])
        for row, p_adj in zip(rows, A.holm([c['steps']['p'] for c in cmps])):
            row.append(A.f_p(p_adj))
        tables.write('diag_expected', 'Semantic frontier that values the unknown (expected) against the utility frontier (4 robots)',
                     ['Sensor range', 'Steps\nutility', 'Steps\nsemantic', 'Steps\nexpected', 'Δ steps expected -\nutility [95% CI]',
                      'Δ SPL [95% CI]', 'p'], rows,
                     note='The expected planner is the semantic frontier (w = 0.1) with corridor and unknown frontier cells '
                          'counted at the prior expected in an unseen room (mean over the non-corridor room types) instead '
                          'of 0. Same 100 test episodes, paired with the utility planner at the same range; p Holm-corrected '
                          'over the two ranges. A test per target category (100 episodes each) was run on macOS only.')

    # 2. when is the target's room seen, compared with the target
    named = lambda lab: not lab.startswith('semantic_w')
    timing = {lab: rows_t for (lab, r), rows_t in timing_all.items() if r == '' and named(lab)}
    order = [t for t in timing if t not in LABEL] + [t for t in ('semantic', 'expected', 'utility', 'nearest') if t in timing]
    rows = []
    for r_suffix in ('', '_r5'):
        found_r = {lab: rows_t for (lab, r), rows_t in timing_all.items() if r == r_suffix and named(lab)}
        for t in [t for t in found_r if t not in LABEL] + [t for t in ('semantic', 'expected', 'utility', 'nearest') if t in found_r]:
            r = found_r[t]
            get = lambda k: np.array([float(x[k]) for x in r], dtype=float)
            lead = get('lead')
            rel = get('explored_relevance')
            mean, half = A.mean_ci(rel[np.isfinite(rel)])
            lo, hi = mean - half, mean + half
            rows.append([LABEL.get(t, run_label(t)), f'{float(r[0]["sensor_range"]):g} m' if 'sensor_range' in r[0] else
                         ('5 m' if r_suffix else f'{C.SENSOR_RANGE:g} m'), f'{np.mean(get("steps")):.1f}',
                         f'{np.nanmean(get("t_room")):.1f}', f'{np.nanmean(get("t_obj")):.1f}', f'{np.nanmean(lead):.1f}',
                         f'{np.nanmedian(lead):.0f}', f'{100 * np.mean(lead[np.isfinite(lead)] <= 1):.0f}%',
                         f'{np.nanmean(rel):.2f} [{lo:.2f}, {hi:.2f}]'])
    if rows:
        tables.write('diag_timing', 'When the team first sees the target\'s room and the target (4 robots)',
                     ['Planner', 'Sensor\nrange', 'Steps', 'Room of the\ntarget seen', 'Target\nseen', 'Gap\n(mean)',
                      'Gap\n(median)', 'Gap ≤ 1\ndecision', 'Relevance of the area\nexplored [95% CI]'], rows,
                     note='Decision steps. Room of the target seen: first decision after which the team has observed a cell '
                          'of a room that holds an instance of the target category (its room type is then known). Gap: '
                          'target seen minus room seen, the only time in which the room label can steer the search. '
                          'Relevance of the area explored: mean P(target | room type) of the free cells known when the '
                          'target is first seen, divided by that of the whole building (1: no preference; compare '
                          'planners at the same range, since the target\'s own room weighs more when less is explored).')
        r = timing[order[0]]
        env_rows = [['Instances of the target category', f'{np.mean([float(x["instances"]) for x in r]):.1f}'],
                    ['Rooms that hold one', f'{np.mean([float(x["target_rooms"]) for x in r]):.1f}'],
                    ['Free area in those rooms', f'{100 * np.mean([float(x["target_room_area"]) for x in r]):.0f}%'],
                    ['Free area in rooms whose prior for the target is ≥ 0.5', f'{100 * np.mean([float(x["likely_area"]) for x in r]):.0f}%']]
        tables.write('diag_prior', 'How much the prior narrows the search (mean over the 100 test episodes)',
                     ['Quantity', 'Mean'], env_rows,
                     note='Ground truth of the test buildings. Success needs any instance of the target category.')
        terms = ['r_step', 'r_explore_ind', 'r_explore_team', 'r_area_ind', 'r_area_team', 'r_seen', 'r_reached']
        names = {'r_step': 'Step penalty', 'r_explore_ind': 'Exploration (own frontiers, heading)',
                 'r_explore_team': 'Exploration (team frontiers)', 'r_area_ind': 'Novel area x relevance (own)',
                 'r_area_team': 'Novel area x relevance (team)', 'r_seen': 'Target seen', 'r_reached': 'Target reached'}
        rows = []
        for t in order:
            r = timing[t]
            vals = {k: np.mean([float(x[k]) for x in r]) for k in terms + ['r_area_ind_plain', 'r_area_team_plain']}
            rows.append([LABEL.get(t, run_label(t))] + [f'{vals[k]:+.2f}' for k in terms]
                        + [f'{vals["r_area_ind"] + vals["r_area_team"] - vals["r_area_ind_plain"] - vals["r_area_team_plain"]:+.2f}'])
        tables.write('diag_reward', 'Reward of an episode split into its terms (per robot, mean over episodes)',
                     ['Planner'] + [names[k] for k in terms] + ['Area terms:\nprior - no prior'], rows,
                     note='Same weights as Episode.run, progress term left out. Last column: area terms with the prior '
                          'minus the same terms computed as in the no-prior ablation (novel area x mean relevance).')

    # 3. which inputs the policy uses, decision by decision
    inputs = {f[len('inputs_'):-len('_n4.csv')]: load_csv(os.path.join(OUT, f)) for f in found
              if f.startswith('inputs_') and f.endswith('_n4.csv')}
    groups = list(GROUPS) + [RELABEL, SWAP]
    glabel = {**{g: GROUPS[g]['label'] for g in GROUPS}, RELABEL: 'room names (renamed, corridors kept)',
              SWAP: 'target category (swapped)'}
    if inputs:
        tags = list(inputs)
        rows = []
        for g in groups:
            row = [glabel[g]]
            for t in tags:
                for search in (1, 0):
                    vals = [float(x[f'node_change_{g}']) for x in inputs[t] if int(x['search']) == search
                            and x.get(f'node_change_{g}', '') != '']
                    row.append(f'{100 * np.mean(vals):.0f}%' if vals else '-')
            rows.append(row)
        header = ['Input changed'] + [f'{run_label(t)}\n{"search" if s else "target known"}'
                                                         for t in tags for s in (1, 0)]
        tables.write('diag_inputs', 'Which inputs drive the decisions: share of decisions whose chosen node changes',
                     header, rows,
                     note='Greedy policy on the 100 test episodes (4 robots). At every decision each input group is '
                          'shuffled across the nodes of the graph (3 times), the robot\'s own node unchanged. Room names: '
                          'every room type but corridor renamed as in the shuffled-labels check (kitchens read as, say, '
                          'bathrooms), corridors and layout unchanged. Target: another category. In both, relevance and '
                          'semantic utility are recomputed. Search: decisions before the target is seen; target known: '
                          'after.')
        rows = []
        lab = {'prior_differs': 'candidates differ in prior features', 'rooms_differ': 'candidates differ in room type',
               'utility_differs': 'candidates differ in frontier utility', 'relevant_frontier': 'some frontier lies in a relevant room',
               'chosen_on_guidepost': 'chosen node is on the guidepost path', 'chosen_max_utility': 'chosen node has the highest utility'}
        for k in SEARCH_COLUMNS:
            rows.append([lab[k]] + [f'{100 * np.mean([float(x[k]) for x in inputs[t] if int(x["search"])]):.0f}%' for t in tags])
        rows.append(['chosen node has the highest prior, when they differ'] + [
            f'{100 * np.mean([float(x["chosen_max_prior"]) for x in inputs[t] if int(x["search"]) and int(x["prior_differs"])]):.0f}%'
            for t in tags])
        tables.write('diag_decisions', 'What the candidate nodes look like during the search (share of decisions)',
                     ['Search decisions'] + [run_label(t) for t in tags], rows,
                     note='Candidates: the neighbouring nodes the robot can move to. Prior features: semantic utility and '
                          'relevance. Relevant room: P(target | room type) > 0.')
        fig_inputs(figs, inputs, [g for g in groups if g != 'goal'], glabel)  # goal flags are empty during the search

    # 4. whole episodes with an input group zeroed
    ko = {}
    groups_ko = [g.replace('+', '_') for g in KNOCKOUTS]
    for f in found:
        if f.startswith('knockout_') and f.endswith('_n4.csv'):
            stem = f[len('knockout_'):-len('_n4.csv')]
            group = next((g for g in sorted(groups_ko, key=len, reverse=True) if stem.endswith('_' + g)), None)
            if group is None:
                continue
            tag = stem[:-len(group) - 1]
            # reference: the same model with all inputs on this machine (timing run), so that a near-tie resolved
            # differently on the machine that wrote results/ cannot enter the pairing
            ref_rows = timing_all.get((tag, ''))
            ref = as_episodes(ref_rows) if ref_rows else episodes_of(load_csv(f'results/{tag}_ideal.csv'), 'policy')
            ko[(tag, group)] = A.paired(as_episodes(load_csv(os.path.join(OUT, f))), ref)
    # the semantic groups were already zeroed by evaluate.py --zero-features (same inputs, same episodes)
    for tag in list(dict.fromkeys(t for t, _ in ko)):
        for group, variant in (('prior', 'zprior'), ('prior_rooms', 'zsem')):
            rows_z = load_csv(f'results/{tag}_{variant}_ideal.csv')
            if (tag, group) not in ko and rows_z:
                ko[(tag, group)] = A.paired(episodes_of(rows_z, 'policy'),
                                            episodes_of(load_csv(f'results/{tag}_ideal.csv'), 'policy'))
    if ko:
        for tag in dict.fromkeys(t for t, _ in ko):
            keys = [k for k in ko if k[0] == tag]
            for k, p in zip(keys, A.holm([ko[k]['steps']['p'] for k in keys])):
                ko[k]['steps']['p_holm'] = p
        tags = list(dict.fromkeys(t for t, _ in ko))
        groups_ko = [g for g in groups_ko if any((t, g) in ko for t in tags)]
        rows = []
        for g in groups_ko:
            row = [g.replace('_', ' + ')]
            for t in tags:
                c = ko.get((t, g))
                row += [A.f_diff(c['steps'], 1), A.f_p(c['steps']['p_holm']), A.f_diff(c['spl'], 3)] if c else ['-', '', '-']
            rows.append(row)
        header = ['Input zeroed'] + [h for t in tags for h in (f'Δ steps {run_label(t)}\n[95% CI]', 'p', 'Δ SPL\n[95% CI]')]
        tables.write('diag_knockout', 'Whole episodes with one input group zeroed, against the same policy with all inputs',
                     header, rows, note='4 robots, ideal channel, paired over the 100 test episodes; p Holm-corrected '
                                        'within each training. Positive steps: the policy needs that input. Prior and '
                                        'prior + rooms: the evaluations with --zero-features in results/.')
        fig_knockout(figs, ko, tags, groups_ko)
    if timing:
        fig_gap(figs, timing, order)

    md += tables.markdown
    md += ['## Figures', ''] + [f'![{name}](figures/{name}.png)\n\n{cap}\n' for name, cap in figs.entries]
    with open(os.path.join(OUT, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    figs.write_tex(OUT, tables.names)
    print(f'wrote {OUT}/report.md')


def fig_inputs(figs, inputs, groups, glabel):
    import analyze as A
    plt = figs.plt
    tags = list(inputs)
    fig, ax = plt.subplots(figsize=(A.TEXT_WIDTH, 0.32 * len(groups) * max(1, len(tags) / 2) + 0.9))
    width = 0.8 / len(tags)
    for j, t in enumerate(tags):
        vals = []
        for g in groups:
            v = [float(x[f'node_change_{g}']) for x in inputs[t] if int(x['search']) and x.get(f'node_change_{g}', '') != '']
            vals.append(100 * np.mean(v) if v else 0.0)
        m = A.method(t) if A.known(t) else None
        y = np.arange(len(groups)) + (j - (len(tags) - 1) / 2) * width
        ax.barh(y, vals, height=width * 0.9, color=m.color if m else A.INK_2, alpha=1.0 if A.seed_of(t)[1] == 0 else 0.55,
                label=run_label(t))
        for yy, v in zip(y, vals):
            ax.text(v + 0.8, yy, f'{v:.0f}%', va='center', fontsize=6.5, color=A.INK_2)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([glabel[g] for g in groups])
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('decisions whose chosen node changes (%)')
    ax.set_title('Search decisions: which input changes the choice')
    ax.legend(loc='lower right')
    fig.tight_layout()
    figs.save(fig, 'diag_inputs', 'Permutation importance of the policy inputs during the search (before the target '
              'is seen): share of decisions whose chosen node changes when one input group is shuffled across the nodes '
              'of the graph, when the room types are renamed (corridors kept), or when the target category is swapped; '
              'semantic features recomputed in the last two.')


def fig_knockout(figs, ko, tags, groups_ko):
    import analyze as A
    from matplotlib.lines import Line2D
    plt = figs.plt
    # without frontier information the policy wanders (tens of steps): left out so the other effects stay readable
    off_scale = [g for g in groups_ko if g == 'frontiers']
    groups_ko = [g for g in groups_ko if g not in off_scale]
    note = ''.join(' Frontiers zeroed, off the scale: ' + ', '.join(
        f'{ko[(t, g)]["steps"]["mean"]:+.0f} steps / {ko[(t, g)]["spl"]["mean"]:+.2f} SPL ({run_label(t)})'
        for t in tags if (t, g) in ko) + '.' for g in off_scale)
    fig, axes = plt.subplots(1, 2, figsize=(A.TEXT_WIDTH, 0.34 * len(groups_ko) + 1.0), sharey=True)
    offs = np.linspace(-0.15, 0.15, len(tags)) if len(tags) > 1 else [0.0]
    for ax, key, title in zip(axes, ('steps', 'spl'), ('Δ steps (zeroed - all inputs)', 'Δ SPL (zeroed - all inputs)')):
        A.zero_line(ax)
        lim = 0.0
        for y, g in enumerate(groups_ko):
            for off, t in zip(offs, tags):
                c = ko.get((t, g))
                if c:
                    cs = c[key]
                    A.interval_marks(ax, y + off, cs['mean'], cs['lo'], cs['hi'], A.method(t), hollow=A.seed_of(t)[1] > 0,
                                     size=4.6 if A.seed_of(t)[1] else 5.4)
                    lim = max(lim, abs(cs['lo']), abs(cs['hi']))
        ax.set_title(title)
        ax.set_xlim(-1.08 * lim, 1.08 * lim)
    A.row_axis(axes, [g.replace('_', ' + ') for g in groups_ko])
    handles = [Line2D([], [], color=A.INK_2, marker='o', ms=5, mfc=A.INK_2 if A.seed_of(t)[1] == 0 else 'white',
                      mec=A.INK_2, lw=1.6, label=run_label(t)) for t in tags]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=1.5)
    figs.save(fig, 'diag_knockout', 'Whole test episodes (4 robots) with one input group of the full model set to zero, '
              'paired with the same model with all inputs: mean difference per episode with 95% bootstrap interval. '
              'Right of zero in steps: the policy needs that input.' + note)


def fig_gap(figs, timing, order):
    import analyze as A
    plt = figs.plt
    fig, ax = plt.subplots(figsize=(A.TEXT_WIDTH * 0.62, 2.3))
    colors = {'semantic': A.METHODS['semantic'].color, 'utility': '#8c8c8c', 'nearest': A.METHODS['nearest'].color}
    bins = np.arange(-0.5, 11.5, 1)
    shown = [t for t in order if t in ('semantic',) or t not in LABEL][:2]
    for t in shown:
        lead = np.array([float(x['lead']) for x in timing[t]], dtype=float)
        lead = lead[np.isfinite(lead)]
        color = colors.get(t) or (A.method(t).color if A.known(t) else A.INK_2)
        ax.hist(np.clip(lead, 0, 10), bins=bins, histtype='step', lw=1.6, color=color, density=True,
                label=LABEL.get(t, run_label(t)))
    ax.set_xticks(range(0, 12, 2))
    ax.set_xticklabels([str(v) for v in range(0, 10, 2)] + ['10+'])
    ax.set_xlabel('decisions between seeing the target\'s room and seeing the target')
    ax.set_ylabel('share of episodes')
    ax.set_title('How early the room label arrives')
    ax.legend()
    fig.tight_layout()
    figs.save(fig, 'diag_gap', 'Decisions between the first view of a room that holds the target and the first view of '
              'the target (4 robots, 100 test episodes). The room label can only steer the search inside this gap.')


if __name__ == '__main__':
    main()
