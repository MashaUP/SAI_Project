"""Fast unit tests for the simulator, the communication layer and the learning pipeline.

Run with:  python -m pytest -q tests
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C  # noqa: E402
from config import CELL_SIZE, FREE, K_SIZE, NUM_HEADING_CANDIDATES, OCCUPIED, R_STEP  # noqa: E402
from semantic_marl.agent import NODE_INPUT_DIM  # noqa: E402
from semantic_marl.belief import LocalBelief, Packet  # noqa: E402
from semantic_marl.buffer import ReplayBuffer  # noqa: E402
from semantic_marl.agent import COL  # noqa: E402
from semantic_marl.comm import CommChannel, Message, resolve_conflicts  # noqa: E402
from semantic_marl.env import SemanticEnv, load_marvel_map  # noqa: E402
from semantic_marl.model import PolicyNet, QNet  # noqa: E402
from semantic_marl.planners import PolicyPlanner, make_planner  # noqa: E402
from semantic_marl.privileged import build_privileged_observation  # noqa: E402
from semantic_marl.rollout import Episode, alternative_node  # noqa: E402
from semantic_marl.semantics import (N_OBJECTS, OBJECT_ROOM_PRIOR, OBJECTS, ROOM_INDEX, generate_semantics,  # noqa: E402
                                     relevance_with_unknown)
from semantic_marl.sensor import fov_raycast  # noqa: E402
from semantic_marl.utils import coords_key  # noqa: E402
from train import episode_seed, map_order, run_critic, sac_update  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_MAP = os.path.join(ROOT, 'maps', 'test', '1.png')


def test_semantic_layer_covers_free_space():
    occ, _ = load_marvel_map(TEST_MAP)
    free = occ == FREE
    sem = generate_semantics(free, np.random.default_rng(0))
    assert np.all(sem.room_id[free] >= 0), 'every free cell must belong to a room or corridor'
    assert np.all(sem.room_id[~free] == -1)
    assert np.all(free[sem.object_map > 0]), 'objects only on free cells'
    assert len(sem.instances) > 0
    assert OBJECT_ROOM_PRIOR.shape[1] == N_OBJECTS


def test_sensor_respects_fov_and_range():
    gt = np.full((60, 60), FREE, dtype=np.uint8)
    gt[:, 45] = OCCUPIED  # a wall
    ys, xs = fov_raycast((30, 30), 20, 0, 90, gt)
    dx, dy = xs - 30, ys - 30
    assert np.all(np.hypot(dx, dy) <= 20 + np.sqrt(2) / 2)  # cell rounding
    assert np.all(xs <= 45), 'no cell behind the wall'
    ang = np.degrees(np.arctan2(dy[(dx != 0) | (dy != 0)], dx[(dx != 0) | (dy != 0)]))
    assert np.all(np.abs(ang) <= 46)
    assert (30 in ys[xs == 30]), 'the robot cell is always observed'


def test_ideal_channel_gives_identical_maps():
    env = SemanticEnv(TEST_MAP, 3, 120, 10, seed=0)
    beliefs = [LocalBelief(env.shape, env.origin_x, env.origin_y, CELL_SIZE) for _ in range(3)]
    comm = CommChannel(3)
    for i in range(3):
        beliefs[i].fuse(env.start_packets[i])
        comm.broadcast(Message(i, 0, 'map', env.start_locations[i], 0.0, packet=env.start_packets[i]), env.start_locations)
    for i in range(3):
        for m in comm.receive(i, 0, 'map'):
            beliefs[i].fuse(m.packet)
    assert all(np.array_equal(beliefs[0].occ, b.occ) and np.array_equal(beliefs[0].obj, b.obj) for b in beliefs[1:])


def test_lossy_channel_drops_everything():
    comm = CommChannel(2, drop_prob=1.0, rng=np.random.default_rng(0))
    comm.broadcast(Message(0, 0, 'map', np.zeros(2), 0.0, packet=Packet.empty()), np.zeros((2, 2)))
    assert comm.receive(1, 0, 'map') == []
    delayed = CommChannel(2, delay=2)
    delayed.broadcast(Message(0, 0, 'map', np.zeros(2), 0.0, packet=Packet.empty()), np.zeros((2, 2)))
    assert delayed.receive(1, 1, 'map') == [] and len(delayed.receive(1, 2, 'map')) == 1


@pytest.fixture(scope='module')
def observed_episode():
    """Episode after the first map round: every robot has its own graph and observation."""
    ep = Episode(TEST_MAP, PolicyPlanner(PolicyNet(NODE_INPUT_DIM, 32, 36)), n_agents=3, seed=1)
    return ep, ep.map_round_and_observe(0)


def test_alternative_node_is_a_free_neighbour_never_the_current_node(observed_episode):
    ep, _ = observed_episode
    agent = ep.agents[0]
    node = agent.nm.find(agent.location)
    own = coords_key(agent.location)
    neighbours = {coords_key(c): np.asarray(c) for c in node.neighbor_list if coords_key(c) != own}
    wanted = next(iter(neighbours.values()))
    taken = {coords_key(wanted)}
    alt = alternative_node(agent, agent.location, wanted, taken)
    assert coords_key(alt) in neighbours and coords_key(alt) not in taken
    # nothing free: the intended node is kept (conflict accepted), the robot never stays where it is
    alt = alternative_node(agent, agent.location, wanted, set(neighbours))
    assert coords_key(alt) == coords_key(wanted)
    # three robots wanting the same node end on three different neighbours
    intents = {i: (wanted, 4.0, agent.location) for i in range(3)}
    finals = [coords_key(resolve_conflicts(i, agent.location, intents, lambda c, t, loc: alternative_node(agent, loc, c, t)))
              for i in range(3)]
    assert len(set(finals)) == 3 and own not in finals


def test_privileged_observation_shares_node_order_with_policy(observed_episode):
    ep, obs_aux = observed_episode
    agent, (obs, aux) = ep.agents[0], obs_aux[0]
    gt = build_privileged_observation(agent, obs, aux, ep.env, ep.true_locations())
    n = obs['node_inputs'].shape[0]
    assert gt['current_index'] == obs['current_index']
    assert np.array_equal(gt['current_edge'], obs['current_edge'])
    assert np.array_equal(gt['frontier_distribution'][:n], obs['frontier_distribution'])
    cols = [COL['dx'], COL['dy'], COL['utility'], COL['best_angle']]
    assert np.allclose(gt['node_inputs'][:n][:, cols], obs['node_inputs'][:, cols]), 'first rows must be the robot graph, same order'
    assert np.all(gt['node_inputs'][:n, -1] == 1) and np.all(gt['node_inputs'][n:, -1] == 0)


@pytest.mark.parametrize('planner', ['nearest', 'semantic', 'utility', 'expected'])
def test_baseline_episode_runs(planner):
    ep = Episode(TEST_MAP, make_planner(planner, rng=np.random.default_rng(0)), n_agents=3, seed=1, max_steps=20)
    metrics, _ = ep.run()
    assert metrics['steps'] <= 20
    assert metrics['belief_divergence'] == 0.0, 'ideal channel: every robot knows everything the team knows'


def test_expected_relevance_ranks_unknown_between_right_and_wrong_rooms():
    toilet = [OBJECTS.index('toilet')]
    rooms = np.array([ROOM_INDEX['bathroom'], ROOM_INDEX['living_room'], ROOM_INDEX['corridor'], -1])
    rel = relevance_with_unknown(rooms, toilet)
    expected_unknown = np.delete(OBJECT_ROOM_PRIOR[:, toilet[0]], ROOM_INDEX['corridor']).mean()
    np.testing.assert_allclose(rel, [OBJECT_ROOM_PRIOR[ROOM_INDEX['bathroom'], toilet[0]], 0, expected_unknown,
                                     expected_unknown], rtol=1e-6)
    assert rel[0] > rel[2] > rel[1]  # right room > unknown > wrong room
    assert not relevance_with_unknown(rooms, []).any()


def test_no_prior_reward_ignores_room_prior(monkeypatch):
    import semantic_marl.rollout as rollout

    def forbidden(*_):
        raise AssertionError('the no-prior ablation must not weight the reward by room relevance')
    monkeypatch.setattr(rollout, 'USE_PRIOR_FEATURES', False)
    monkeypatch.setattr(rollout, 'relevance_of_room_types', forbidden)
    ep = Episode(TEST_MAP, make_planner('nearest', rng=np.random.default_rng(0)), n_agents=2, seed=1, max_steps=5)
    ep.run()


def test_training_batch_shapes_and_losses():
    torch.manual_seed(0)
    policy = PolicyNet(NODE_INPUT_DIM, 32, 36)
    ep = Episode(TEST_MAP, PolicyPlanner(policy), n_agents=2, seed=2, max_steps=4, collect=True)
    _, data = ep.run()
    assert len(data) == 2 * ep.metrics['steps']
    buf = ReplayBuffer(100)
    buf.extend(data)
    obs, next_obs, state, next_state, action, reward, done = buf.sample(4, 'cpu', True, True)
    logp = policy(*obs)
    assert logp.shape == (4, K_SIZE * NUM_HEADING_CANDIDATES)
    assert torch.allclose(logp.exp().sum(dim=1), torch.ones(4), atol=1e-4)
    q = QNet(NODE_INPUT_DIM, 32, 36, 3)
    qv = run_critic(q, state)
    assert qv.shape == (4, K_SIZE * NUM_HEADING_CANDIDATES, 1)
    assert torch.isfinite(torch.gather(qv, 1, action)).all()
    # actions are never masked ones
    assert all(tr['action'] // NUM_HEADING_CANDIDATES < len(tr['obs']['current_edge']) for tr in data)


def test_transitions_are_linked_and_timeout_is_not_terminal():
    torch.manual_seed(0)
    ep = Episode(TEST_MAP, PolicyPlanner(PolicyNet(NODE_INPUT_DIM, 32, 36)), n_agents=2, seed=2, max_steps=4, collect=True)
    _, data = ep.run()
    steps = ep.metrics['steps']
    for i in range(2):
        tr = data[i * steps:(i + 1) * steps]
        assert all(t['next_obs'] is u['obs'] and t['next_gt'] is u['gt'] for t, u in zip(tr, tr[1:])), 'next state by reference'
        assert all(t['done'] == 0 for t in tr[:-1])
        assert tr[-1]['done'] == int(ep.env.done), 'a timeout must not be stored as terminal'
    assert not ep.env.done, 'seed 2 does not finish in 4 steps, so the timeout path is what was tested'


def test_sac_update_runs_and_changes_parameters():
    torch.manual_seed(0)
    policy = PolicyNet(NODE_INPUT_DIM, 32, 36)
    ep = Episode(TEST_MAP, PolicyPlanner(policy), n_agents=2, seed=2, max_steps=4, collect=True)
    buf = ReplayBuffer(100)
    buf.extend(ep.run()[1])
    q1, q2, t1, t2 = (QNet(NODE_INPUT_DIM, 32, 36, 3) for _ in range(4))
    log_alpha = torch.tensor([-2.0], requires_grad=True)
    opts = tuple(torch.optim.Adam(p, lr=1e-3) for p in (policy.parameters(), q1.parameters(), q2.parameters(), [log_alpha]))
    before = [p.detach().clone() for p in list(policy.parameters()) + list(q1.parameters())] + [log_alpha.detach().clone()]
    stats = sac_update(buf.sample(4, 'cpu', True, True), policy, q1, q2, t1, t2, opts, log_alpha, 0.1)
    assert np.all(np.isfinite(stats))
    after = list(policy.parameters()) + list(q1.parameters()) + [log_alpha]
    assert all(not torch.equal(b, a.detach()) for b, a in zip(before, after) if a.grad is not None and a.grad.abs().sum() > 0)
    assert any(not torch.equal(b, a.detach()) for b, a in zip(before, after))


def test_attention_matches_masked_softmax_reference():
    from semantic_marl.model import MultiHeadAttention
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4)
    b, n = 3, 9
    x = torch.randn(b, n, 32)
    real = torch.tensor([9, 6, 4])
    pad = torch.arange(n)[None, :] >= real[:, None]                        # (b, n) True = padded
    edge = torch.rand(b, n, n) > 0.6                                       # True = no edge
    edge[:, torch.arange(n), torch.arange(n)] = False                      # every node attends to itself

    out, _ = mha(x, key_padding_mask=pad.unsqueeze(1), attn_mask=edge)

    q, k, v = (torch.einsum('bnd,hde->hbne', x, w) for w in (mha.w_query, mha.w_key, mha.w_value))
    u = torch.einsum('hbne,hbme->hbnm', q, k) / (mha.key_dim ** 0.5)
    u = u.masked_fill((edge | pad.unsqueeze(1)).unsqueeze(0), -1e8)
    heads = torch.einsum('hbnm,hbme->hbne', torch.softmax(u, dim=-1), v)
    ref = torch.einsum('hbne,hed->bnd', heads, mha.w_out)
    for i, r in enumerate(real):
        assert torch.allclose(out[i, :r], ref[i, :r], atol=1e-5)


def test_critic_chunking_does_not_change_the_update():
    torch.manual_seed(0)
    policy = PolicyNet(NODE_INPUT_DIM, 32, 36)
    ep = Episode(TEST_MAP, PolicyPlanner(policy), n_agents=2, seed=2, max_steps=6, collect=True)
    buf = ReplayBuffer(100)
    buf.extend(ep.run()[1])
    results = []
    for chunks in (1, 4):
        torch.manual_seed(1)
        pol = PolicyNet(NODE_INPUT_DIM, 32, 36)
        q1, q2, t1, t2 = (QNet(NODE_INPUT_DIM, 32, 36, 3) for _ in range(4))
        log_alpha = torch.tensor([-2.0], requires_grad=True)
        opts = tuple(torch.optim.Adam(p, lr=1e-3) for p in (pol.parameters(), q1.parameters(), q2.parameters(), [log_alpha]))
        import random
        random.seed(5)
        results.append(sac_update(buf.sample(8, 'cpu', True, True, chunks=chunks), pol, q1, q2, t1, t2, opts, log_alpha, 0.1))
    assert np.allclose(results[0], results[1], atol=1e-5)


def test_belief_fusion_recovers_from_noise():
    from semantic_marl.belief import LocalBelief, Packet
    from config import FREE
    ys, xs = np.array([2, 3]), np.array([2, 3])
    occ = np.array([FREE, FREE], dtype=np.uint8)
    clean = Packet(ys, xs, occ, np.array([1, 2], dtype=np.int8), np.array([0, 4], dtype=np.int16))
    noisy = Packet(ys, xs, occ, np.array([5, 6], dtype=np.int8), np.array([7, 0], dtype=np.int16))

    fused = LocalBelief((6, 6), 0.0, 0.0, 0.4, use_fusion=True)
    fused.fuse(clean)
    fused.fuse(clean)
    fused.fuse(noisy)
    assert np.array_equal(fused.room[ys, xs], [1, 2])
    assert np.array_equal(fused.obj[ys, xs], [0, 4])

    plain = LocalBelief((6, 6), 0.0, 0.0, 0.4, use_fusion=False)
    plain.fuse(clean)
    plain.fuse(noisy)
    assert np.array_equal(plain.room[ys, xs], [5, 6])
    assert np.array_equal(plain.obj[ys, xs], [7, 0])


def test_env_semantic_noise_preserves_seed_layout():
    clean = SemanticEnv(TEST_MAP, n_agents=2, fov=120, sensor_range=10, seed=4)
    noisy = SemanticEnv(TEST_MAP, n_agents=2, fov=120, sensor_range=10, seed=4, room_noise=0.5, obj_fn=0.5, obj_fp=0.1)
    assert np.array_equal(clean.ground_truth, noisy.ground_truth)
    assert clean.targets == noisy.targets
    assert np.allclose(clean.start_locations, noisy.start_locations)
    p_clean = clean.sense(clean.start_locations[0], clean.start_headings[0])
    p_noisy = noisy.sense(noisy.start_locations[0], noisy.start_headings[0])
    assert np.array_equal(p_clean.ys, p_noisy.ys) and np.array_equal(p_clean.xs, p_noisy.xs)
    assert not (np.array_equal(p_clean.room, p_noisy.room) and np.array_equal(p_clean.obj, p_noisy.obj))


def test_room_label_shuffle_changes_only_the_room_labels():
    plain = SemanticEnv(TEST_MAP, n_agents=2, fov=120, sensor_range=10, seed=4)
    shuffled = SemanticEnv(TEST_MAP, n_agents=2, fov=120, sensor_range=10, seed=4, room_shuffle=True)
    # same episode: building, objects, target and start poses
    assert np.array_equal(plain.ground_truth, shuffled.ground_truth)
    assert plain.targets == shuffled.targets
    assert np.allclose(plain.start_locations, shuffled.start_locations)
    a, b = plain.initial_packet, shuffled.initial_packet
    assert np.array_equal(a.obj, b.obj) and np.array_equal(a.occ, b.occ)
    # every non-corridor room type becomes another one, consistently; corridors and walls stay
    assert np.array_equal(b.room, np.where(a.room >= 0, shuffled.room_map[np.maximum(a.room, 0)], a.room))
    assert shuffled.room_map[0] == 0 and np.all(shuffled.room_map[1:] != np.arange(1, len(shuffled.room_map)))
    assert sorted(shuffled.room_map) == list(range(len(shuffled.room_map)))


@pytest.mark.parametrize('planner', ['nearest', 'utility'])
def test_room_label_shuffle_does_not_change_a_planner_without_semantics(planner):
    # the nearest and utility frontier baselines never read room labels, so their episodes must be identical
    runs = []
    for shuffle in (False, True):
        ep = Episode(TEST_MAP, make_planner(planner, rng=np.random.default_rng(0)), n_agents=2, seed=3, max_steps=6,
                     room_shuffle=shuffle)
        metrics, _ = ep.run()
        runs.append((metrics['steps'], metrics['success'], metrics['total_dist'], ep.true_locations()))
    assert runs[0][:3] == runs[1][:3]
    assert all(np.allclose(p, q) for p, q in zip(runs[0][3], runs[1][3]))


def test_feature_flag_check_allows_only_the_requested_test_time_zeroing(monkeypatch):
    import semantic_marl.agent as agent
    ckpt = {'feature_flags': {'use_prior': True, 'use_room': True}}
    agent.check_feature_flags(ckpt, 'full.pth')
    monkeypatch.setattr(agent, 'USE_PRIOR_FEATURES', False)
    with pytest.raises(ValueError):
        agent.check_feature_flags(ckpt, 'full.pth')  # silently different inputs: refused
    agent.check_feature_flags(ckpt, 'full.pth', zeroed=('prior',))
    with pytest.raises(ValueError):
        agent.check_feature_flags(ckpt, 'full.pth', zeroed=('prior', 'room'))  # rooms are still on


def test_training_seed_changes_the_environment_sequence():
    # seed 0 keeps the sequence of the runs in results/
    assert episode_seed(0, 7) == 7
    assert list(map_order(0, 5)) == [0, 1, 2, 3, 4]
    # another seed visits every map once per pass, in its own order, with buildings seed 0 never uses
    order = map_order(1, 4000)
    assert sorted(order) == list(range(4000))
    assert (order != np.arange(4000)).mean() > 0.99
    assert episode_seed(1, 1) > episode_seed(0, 100_000)


def test_diagnostic_knockouts_change_only_the_chosen_inputs(observed_episode):
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import diagnose_semantics as D
    from semantic_marl.semantics import ROOM_INDEX, relevance_of_room_types
    ep, obs_aux = observed_episode
    agent, (obs, aux) = ep.agents[0], obs_aux[0]
    cur = aux['current']
    rng = np.random.default_rng(0)
    prior = D.column_index(['sem_utility', 'relevance'])
    rest = np.setdiff1d(np.arange(obs['node_inputs'].shape[1]), prior)
    zeroed = D.knock(obs, ['prior'], 'zero', rng, cur)
    assert np.all(zeroed['node_inputs'][:, prior] == 0)
    assert np.array_equal(zeroed['node_inputs'][:, rest], obs['node_inputs'][:, rest])
    shuffled = D.knock(obs, ['frontiers'], 'shuffle', rng, cur)
    for col in D.column_index(['utility', 'best_angle']):  # values move between nodes, the robot's own node stays
        assert np.allclose(np.sort(shuffled['node_inputs'][:, col]), np.sort(obs['node_inputs'][:, col]))
        assert shuffled['node_inputs'][cur, col] == obs['node_inputs'][cur, col]
    assert np.array_equal(shuffled['frontier_distribution'][cur], obs['frontier_distribution'][cur])
    occ = D.knock(obs, ['teammates'], 'zero', rng, cur)['node_inputs'][:, COL['occupancy']]
    assert occ.max() == 0 and occ[cur] == -1, 'teammates disappear, the robot itself stays marked'
    swapped = D.swap_target(agent, obs, aux, rng)
    other = int(np.argmax(swapped['node_inputs'][0, COL['targets']]))
    assert other not in agent.remaining_targets
    assert np.allclose(swapped['node_inputs'][:, COL['relevance']], relevance_of_room_types(aux['room'], [other]))
    assert obs['node_inputs'][0, COL['targets'].start + agent.remaining_targets[0]] == 1, 'the original is untouched'
    renamed = D.relabel_rooms(agent, obs, aux, rng)['node_inputs']
    rooms, new_rooms = obs['node_inputs'][:, COL['room']], renamed[:, COL['room']]
    known = rooms.sum(axis=1) > 0
    old_t, new_t = rooms[known].argmax(axis=1), new_rooms[known].argmax(axis=1)
    corridor = ROOM_INDEX['corridor']
    assert np.all((new_t == corridor) == (old_t == corridor)), 'corridors stay corridors'
    assert np.all(new_t[old_t != corridor] != old_t[old_t != corridor]), 'every other room type is renamed'
    assert len({(a, b) for a, b in zip(old_t, new_t)}) == len(set(old_t)), 'one consistent renaming per decision'
    assert np.allclose(renamed[known, COL['relevance']], relevance_of_room_types(new_t, agent.remaining_targets))
    assert np.array_equal(renamed[:, rest[~np.isin(rest, D.column_index(['room']))]],
                          obs['node_inputs'][:, rest[~np.isin(rest, D.column_index(['room']))]])


# ---------------------------------------------------------------------------------------------- end-to-end semantics
def _collected_episode(planner='nearest', n_agents=2, steps=5, **kwargs):
    ep = Episode(TEST_MAP, make_planner(planner, rng=np.random.default_rng(0)), n_agents=n_agents, seed=2, max_steps=steps,
                 collect=True, **kwargs)
    return ep, ep.run()[1]


def test_flags_off_keep_the_old_observation_layout():
    from semantic_marl.agent import E2E_FEATURES, LEGACY_INPUT_DIM, feature_flags
    assert NODE_INPUT_DIM == LEGACY_INPUT_DIM == 30 and E2E_FEATURES == 21
    assert COL['target_known'] == 29 and COL['frontier_rooms'].start == 30 and COL['objects_seen'].stop == 51
    assert feature_flags()['e2e'] is False


def test_feature_flag_check_refuses_an_e2e_mismatch(monkeypatch):
    import semantic_marl.agent as agent
    old = {'feature_flags': {'use_prior': True, 'use_room': True}}  # trained before the flag existed: no e2e
    agent.check_feature_flags(old, 'old.pth')
    monkeypatch.setattr(agent, 'USE_E2E_FEATURES', True)
    with pytest.raises(ValueError):
        agent.check_feature_flags(old, 'old.pth')
    e2e = {'feature_flags': {'use_prior': True, 'use_room': True, 'e2e': True}}
    agent.check_feature_flags(e2e, 'e2e.pth')
    monkeypatch.setattr(agent, 'USE_E2E_FEATURES', False)
    with pytest.raises(ValueError):
        agent.check_feature_flags(e2e, 'e2e.pth')


E2E_SCRIPT = r'''
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from semantic_marl.agent import COL, NODE_INPUT_DIM
from semantic_marl.planners import make_planner
from semantic_marl.privileged import build_privileged_observation
from semantic_marl.rollout import Episode
from semantic_marl.semantics import N_OBJECTS, N_ROOM_TYPES
from semantic_marl.utils import get_cell_position_from_coords
assert NODE_INPUT_DIM == 51, NODE_INPUT_DIM
ep = Episode(sys.argv[2], make_planner('nearest', rng=np.random.default_rng(0)), n_agents=2, seed=2, max_steps=4)
obs_aux = ep.map_round_and_observe(0)
for step in range(3):
    decisions = [ep.planner.act(a, o, x) for a, (o, x) in zip(ep.agents, obs_aux)]
    finals, headings = ep.intent_round(step, decisions, obs_aux)
    ep.execute(step, finals, headings)
    obs_aux = ep.map_round_and_observe(step + 1)
for a, (obs, aux) in zip(ep.agents, obs_aux):
    x = obs['node_inputs']
    assert x.shape[1] == 51
    assert np.all(x[:, COL['sem_utility']] == 0) and np.all(x[:, COL['relevance']] == 0), 'the hand-written prior is off'
    fr = x[:, COL['frontier_rooms']]
    assert fr.shape[1] == N_ROOM_TYPES + 1 and np.allclose(fr.sum(axis=1), x[:, COL['utility']], atol=1e-5), 'rows sum to the frontier count'
    assert fr.sum() > 0
    # objects_seen against the definition, from the robot's own belief
    b = a.belief
    ys, xs = np.nonzero(b.obj > 0)
    assert len(ys) > 0, 'the test episode must have seen an object'
    pts = np.stack((xs * 0.4 + b.map_info.map_origin_x, ys * 0.4 + b.map_info.map_origin_y), axis=1)
    expected = np.zeros((len(aux['coords']), N_OBJECTS), dtype=np.float32)
    for i, c in enumerate(aux['coords']):
        for p, cat in zip(pts, b.obj[ys, xs] - 1):
            if np.linalg.norm(p - c) <= 4.0 + 1e-9:
                expected[i, cat] = 1
    assert np.array_equal(x[:, COL['objects_seen']], expected) and expected.sum() > 0
    # critic: same node order, explored flag last, objects of the true room on every node, prior still 0
    gt = build_privileged_observation(a, obs, aux, ep.env, ep.true_locations())
    n = x.shape[0]
    assert gt['node_inputs'].shape[1] == 52
    assert np.all(gt['node_inputs'][:n, -1] == 1) and np.all(gt['node_inputs'][n:, -1] == 0)
    assert np.all(gt['node_inputs'][:, COL['relevance']] == 0)
    order_cells = get_cell_position_from_coords(aux['coords'], ep.env.gt_info).reshape(-1, 2)
    truth = np.zeros((len(order_cells), N_OBJECTS), dtype=bool)
    for i, (cx, cy) in enumerate(order_cells):
        rid = ep.env.semantics.room_id[cy, cx]
        for inst in ep.env.semantics.instances:
            if inst['room'] == rid:
                truth[i, inst['category']] = True
    assert np.array_equal(gt['node_inputs'][:n, COL['objects_seen']] > 0, truth)
    assert np.allclose(gt['node_inputs'][:n, COL['frontier_rooms']], fr)
    assert np.all(gt['node_inputs'][n:, COL['frontier_rooms']] == 0)
print('ok')
'''


def test_e2e_observation_and_privileged_columns():
    import subprocess
    env = dict(os.environ, SEMMARL_E2E='1')
    out = subprocess.run([sys.executable, '-c', E2E_SCRIPT, ROOT, TEST_MAP], env=env, cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip().endswith('ok'), out.stderr[-2000:]


def test_aux_labels_are_the_objects_of_the_true_room():
    from semantic_marl.utils import get_cell_position_from_coords
    ep, data = _collected_episode(aux_labels=True)
    assert 'aux_labels' not in _collected_episode()[1][0]['obs'], 'labels are stored only when asked for'
    # the first transition of robot 0 was built from the first observation of a same-seed episode: rebuild it
    twin = Episode(TEST_MAP, make_planner('nearest', rng=np.random.default_rng(0)), n_agents=2, seed=2, max_steps=5)
    coords = twin.map_round_and_observe(0)[0][1]['coords']
    labels = np.unpackbits(data[0]['obs']['aux_labels'], axis=1, count=N_OBJECTS).astype(bool)
    sem = ep.env.semantics
    cells = get_cell_position_from_coords(coords, ep.env.gt_info).reshape(-1, 2)
    truth = np.zeros((len(cells), N_OBJECTS), dtype=bool)
    for i, (x, y) in enumerate(cells):
        for inst in sem.instances:
            if inst['room'] == sem.room_id[y, x]:
                truth[i, inst['category']] = True
    assert labels.shape == truth.shape and labels.any() and np.array_equal(labels, truth)


def test_e2e_reward_is_recomputed_from_its_ingredients(monkeypatch):
    import random
    import semantic_marl.rollout as rollout
    from config import W_EXPLORE, W_SEMANTIC_IND, W_SEMANTIC_TEAM
    from semantic_marl.buffer import blend_reward
    from semantic_marl.semantics import NOVEL_CELL_CONSTANT
    monkeypatch.setattr(rollout, 'USE_E2E_FEATURES', True)
    _, data = _collected_episode(prior_weight=0.3)
    assert all(np.isclose(tr['reward'], blend_reward(tr['reward_parts'], 0.3)) for tr in data)
    _, data0 = _collected_episode(prior_weight=0.0)
    _, data1 = _collected_episode(prior_weight=1.0)
    for tr, t0, t1 in zip(data, data0, data1):
        assert tr['reward_parts'] == t0['reward_parts'] == t1['reward_parts'], 'the ingredients do not depend on the weight'
        rest, ip, ic, tp, tc, ex = tr['reward_parts']
        # w = 0: a constant weight per novel cell, no number of the prior table; w = 1: the prior only
        # (default reward: the MARVEL exploration terms weigh W_EXPLORE, as before they were kept apart)
        assert np.isclose(t0['reward'], rest + W_EXPLORE * ex + NOVEL_CELL_CONSTANT * (W_SEMANTIC_IND * ic + W_SEMANTIC_TEAM * tc))
        assert np.isclose(t1['reward'], rest + W_EXPLORE * ex + W_SEMANTIC_IND * ip + W_SEMANTIC_TEAM * tp)
    assert any(tr['reward_parts'][2] > 0 for tr in data), 'some novel area must have been seen'
    # the buffer re-weights at sampling time
    buf = ReplayBuffer(100)
    buf.extend(data)
    random.seed(0)
    reward = buf.sample(len(data), 'cpu', True, True, prior_weight=0.0)[5].flatten().numpy()
    assert np.allclose(np.sort(reward), np.sort([t['reward'] for t in data0]), atol=1e-5)


def test_aux_head_loss_decreases_and_sac_update_logs_it():
    import random
    from train import aux_terms
    torch.manual_seed(0)
    ep, data = _collected_episode(aux_labels=True, n_agents=2, steps=4)
    buf = ReplayBuffer(100)
    buf.extend(data)
    random.seed(1)
    batch = buf.sample(len(data), 'cpu', True, True, extras=True)
    obs, labels = batch[0], batch[-1]['aux_labels']
    policy = PolicyNet(NODE_INPUT_DIM, 32, 36, aux_objects=N_OBJECTS)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        _, logits = policy.forward_with_aux(*obs)
        bce, acc = aux_terms(logits, labels, obs[1])
        first = bce.item() if first is None else first
        opt.zero_grad(); bce.backward(); opt.step()
    assert bce.item() < 0.7 * first
    q1, q2, t1, t2 = (QNet(NODE_INPUT_DIM, 32, 36, 3) for _ in range(4))
    log_alpha = torch.tensor([-2.0], requires_grad=True)
    opts = tuple(torch.optim.Adam(p, lr=1e-3) for p in (policy.parameters(), q1.parameters(), q2.parameters(), [log_alpha]))
    stats = sac_update(buf.sample(4, 'cpu', True, True, extras=True), policy, q1, q2, t1, t2, opts, log_alpha, 0.1, aux_weight=1.0)
    assert len(stats) == 11 and np.all(np.isfinite(stats))


def test_blend_reward_with_six_parts():
    from config import W_EXPLORE, W_SEMANTIC_IND, W_SEMANTIC_TEAM
    from semantic_marl.buffer import blend_reward
    from semantic_marl.semantics import NOVEL_CELL_CONSTANT as c
    five = [1.0, 2.0, 3.0, 4.0, 5.0]
    base = 1.0 + W_SEMANTIC_IND * (0.5 * 2 + 0.5 * c * 3) + W_SEMANTIC_TEAM * (0.5 * 4 + 0.5 * c * 5)
    assert np.isclose(blend_reward(five, 0.5), base), 'five parts: the MARVEL terms are inside `rest`'
    assert np.isclose(blend_reward(five + [2.0], 0.5), base + W_EXPLORE * 2.0), 'default explore weight'
    assert np.isclose(blend_reward(five + [2.0], 0.5, 0.1), base + 0.2)
    assert np.allclose(blend_reward(np.array([five + [2.0]] * 3), 0.5, 0.0), base)


def test_in_target_room_follows_the_true_rooms():
    env = Episode(TEST_MAP, make_planner('nearest', rng=np.random.default_rng(0)), n_agents=2, seed=2, max_steps=2).env
    sem = env.semantics
    inst = sem.instances[0]
    ys, xs = np.nonzero(sem.room_id == inst['room'])
    other = [c for c in range(N_OBJECTS) if not any(i['room'] == inst['room'] and i['category'] == c for i in sem.instances)]
    assert env.in_target_room(ys, xs, [inst['category']]).all()
    assert not env.in_target_room(ys, xs, other).any() and not env.in_target_room(ys, xs, []).any()
    wy, wx = np.nonzero(sem.room_id < 0)
    assert not env.in_target_room(wy, wx, list(range(N_OBJECTS))).any(), 'walls and unknown cells belong to no room'
    assert env.in_target_room(ys, xs, other + [inst['category']]).all(), 'any of the targets will do'


def test_e2e_reward_fixes(monkeypatch):
    import semantic_marl.rollout as rollout
    monkeypatch.setattr(rollout, 'USE_E2E_FEATURES', True)
    _, base = _collected_episode(steps=6)
    # a different reward never changes the behaviour of a fixed planner: same episode, other rewards
    _, room = _collected_episode(steps=6, room_weight=2.0)
    assert [t['action'] for t in base] == [t['action'] for t in room]
    assert all(r['reward_parts'][0] >= b['reward_parts'][0] for r, b in zip(room, base))
    assert any(r['reward_parts'][0] > b['reward_parts'][0] for r, b in zip(room, base)), 'cells of a target room were found'
    # exploration off once every target is known: step penalty, bonuses and progress stay, the rest is zero
    ep, _ = _collected_episode(steps=2, explore_off_when_known=True, target_reward=50.0)
    info = [{'explore_reward': 1.0, 'novel_prior': 3.0, 'novel_count': 4, 'novel_room': 5}] * ep.n_agents
    novel = (6.0, 7, 8)
    _, known = ep._e2e_rewards(info, [0.0] * ep.n_agents, [], [], [], novel, all_known=True)
    _, unknown = ep._e2e_rewards(info, [0.0] * ep.n_agents, [], [], [], novel, all_known=False)
    assert all(p[1:] == [0.0] * 5 for p in known) and all(p[0] == R_STEP for p in known)
    assert all(p[1] > 0 and p[5] != 0 for p in unknown)
    _, reached = ep._e2e_rewards(info, [0.0] * ep.n_agents, [], [], [0], novel, all_known=True)
    assert all(np.isclose(p[0], R_STEP + 50.0) for p in reached), 'target_reward replaces R_TARGET_REACHED'


def test_resume_from_flag_parses(monkeypatch):
    import train
    monkeypatch.setattr(sys, 'argv', ['train.py', '--run-name', 'x', '--resume-from', 'runs/a/model/checkpoint.pth',
                                      '--target-reward', '50', '--room-weight', '2', '--explore-final', '0.1',
                                      '--explore-off-when-known'])
    args = train.parse_args()
    assert args.resume_from == 'runs/a/model/checkpoint.pth' and args.target_reward == 50 and args.room_weight == 2
    assert args.explore_final == 0.1 and args.explore_off_when_known
    kw = train.episode_kwargs(args)
    assert kw['target_reward'] == 50 and kw['room_weight'] == 2 and kw['explore_off_when_known']
    assert train.explore_weight(0, 2000, 0.1) == C.W_EXPLORE and np.isclose(train.explore_weight(5000, 2000, 0.1), 0.1)
    monkeypatch.setattr(sys, 'argv', ['train.py'])
    d = train.parse_args()
    assert d.resume_from is None and d.target_reward == C.R_TARGET_REACHED and d.explore_final == C.W_EXPLORE


def _shaped_episode(seed, steps, monkeypatch=None, frontier_weight=None, **kwargs):
    import semantic_marl.rollout as rollout
    if frontier_weight is not None:
        monkeypatch.setattr(rollout, 'W_FRONTIER_POTENTIAL', frontier_weight)
    ep = Episode(TEST_MAP, make_planner('nearest', rng=np.random.default_rng(0)), n_agents=2, seed=seed, max_steps=steps,
                 collect=True, potential_shaping=True, prior_weight=0.5, **kwargs)
    metrics, data = ep.run()
    n = len(data) // ep.n_agents  # robot-major
    return metrics, [data[i * n:(i + 1) * n] for i in range(ep.n_agents)]


def _discounted(values):
    return float(sum(C.GAMMA ** t * v for t, v in enumerate(values)))


def test_potential_shaping_telescopes_on_a_successful_episode(monkeypatch):
    import semantic_marl.rollout as rollout
    from semantic_marl.buffer import blend_reward
    monkeypatch.setattr(rollout, 'USE_E2E_FEATURES', True)
    metrics, robots = _shaped_episode(2, 40, room_weight=2.0)
    assert metrics['success'] == 1 and metrics['steps'] >= 2
    # a second run with the shaped frontier and room terms removed (the nearest-frontier planner ignores rewards, so it is
    # the same episode): what the shaping adds is the difference of the two, and must sum to 0
    monkeypatch.setattr(rollout, 'W_FRONTIER_POTENTIAL', 0.0)
    _, plain = _shaped_episode(2, 40, room_weight=0.0)
    for shaped, base in zip(robots, plain):
        assert len(shaped) == len(base)
        for k in (1, 2, 3, 4):  # prior and count, individual and team: pure potential terms
            assert abs(_discounted([t['reward_parts'][k] for t in shaped])) < 1e-9
        assert all(t['reward_parts'][5] == 0.0 for t in shaped)
        assert abs(_discounted([a['reward_parts'][0] - b['reward_parts'][0] for a, b in zip(shaped, base)])) < 1e-9
        for w in (0.0, 0.5, 1.0):
            diff = [blend_reward(a['reward_parts'], w) - blend_reward(b['reward_parts'], w) for a, b in zip(shaped, base)]
            # the plain run also shapes prior and count: take the shaped part of both away
            novel = [blend_reward([0] + list(a['reward_parts'][1:5]) + [0], w) for a in shaped]
            assert abs(_discounted(novel)) < 1e-9
            assert abs(_discounted(diff)) < 1e-9
    assert any(abs(t['reward_parts'][1]) > 1e-6 for t in robots[0]), 'the shaped terms are not all zero'


def test_potential_shaping_gives_no_terminal_refund_on_a_timeout(monkeypatch):
    import semantic_marl.rollout as rollout
    monkeypatch.setattr(rollout, 'USE_E2E_FEATURES', True)
    metrics, robots = _shaped_episode(3, 4)
    assert metrics['success'] == 0 and all(t['done'] == 0 for t in robots[0])
    # not terminal: F = gamma * c' - c on every step, so the discounted sum is gamma^T * (total) - not zero
    for k in (1, 2, 3, 4):
        assert abs(_discounted([t['reward_parts'][k] for t in robots[0]])) > 1e-6
        assert all(np.isfinite(t['reward_parts'][k]) for t in robots[0])


def test_potential_shaping_flags(monkeypatch):
    import train
    monkeypatch.setattr(sys, 'argv', ['train.py', '--potential-shaping'])
    with pytest.raises(SystemExit):
        train.parse_args()  # needs --e2e
    monkeypatch.setattr(sys, 'argv', ['train.py', '--e2e', '--potential-shaping', '--explore-off-when-known'])
    with pytest.raises(SystemExit):
        train.parse_args()
    monkeypatch.setattr(sys, 'argv', ['train.py', '--e2e', '--potential-shaping'])
    args = train.parse_args()
    assert train.episode_kwargs(args)['potential_shaping'] is True
    monkeypatch.setattr(sys, 'argv', ['train.py'])
    assert train.episode_kwargs(train.parse_args())['potential_shaping'] is False
