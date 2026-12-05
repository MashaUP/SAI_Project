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
from semantic_marl.comm import CommChannel, Message, resolve_conflicts  # noqa: E402
from semantic_marl.env import SemanticEnv, load_marvel_map  # noqa: E402
from semantic_marl.model import PolicyNet, QNet  # noqa: E402
from semantic_marl.planners import PolicyPlanner, make_planner  # noqa: E402
from semantic_marl.rollout import Episode  # noqa: E402
from semantic_marl.semantics import N_OBJECTS, OBJECT_ROOM_PRIOR, generate_semantics  # noqa: E402
from semantic_marl.sensor import fov_raycast  # noqa: E402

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


def test_conflict_resolution_is_consistent():
    nodes = np.array([[0, 0], [4, 0], [0, 4], [4, 4], [8, 0]], dtype=float)

    def make_alt(order):  # each robot stores its nodes in a different order
        arr = nodes[order]

        def alt(c, taken):
            d = np.round(np.linalg.norm(arr - c, axis=1), 3)
            for j in np.lexsort((arr[:, 1], arr[:, 0], d)):
                if (arr[j, 0], arr[j, 1]) not in taken:
                    return arr[j]
            return c
        return alt

    intents = {0: (nodes[1], 4.0), 1: (nodes[1], 4.0), 2: (nodes[1], 4.0)}
    rng = np.random.default_rng(0)
    finals = [tuple(resolve_conflicts(i, None, intents, make_alt(rng.permutation(5)))) for i in range(3)]
    assert len(set(finals)) == 3


@pytest.mark.parametrize('planner', ['nearest', 'semantic'])
def test_baseline_episode_runs(planner):
    ep = Episode(TEST_MAP, make_planner(planner, rng=np.random.default_rng(0)), n_agents=3, seed=1, max_steps=20)
    metrics, _ = ep.run()
    assert metrics['steps'] <= 20
    assert metrics['belief_divergence'] == 0.0, 'ideal channel: every robot knows everything the team knows'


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
    qv = q(*state)
    assert qv.shape == (4, K_SIZE * NUM_HEADING_CANDIDATES, 1)
    assert torch.isfinite(torch.gather(qv, 1, action)).all()
    # actions are never masked ones
    assert all(tr['action'] // NUM_HEADING_CANDIDATES < len(tr['obs']['current_edge']) for tr in data)
