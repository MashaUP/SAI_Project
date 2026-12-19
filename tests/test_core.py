"""Fast unit tests for the simulator, the communication layer and the learning pipeline.

Run with:  python -m pytest -q tests
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CELL_SIZE, FREE, K_SIZE, NUM_HEADING_CANDIDATES, OCCUPIED  # noqa: E402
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
