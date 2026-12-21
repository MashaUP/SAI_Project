import numpy as np
import pytest
from config import GAMMA, NODE_RESOLUTION, R_STEP
from semantic_marl.rollout import Episode, frontier_distance_potential
from semantic_marl.planners import make_planner
from semantic_marl.buffer import blend_reward
from train import auxiliary_weight


def test_auxiliary_schedule():
    assert [auxiliary_weight(e, 1, 2000) for e in (0, 1000, 2000, 4000)] == [1, .5, 0, 0]
    assert auxiliary_weight(4000, 1, 0) == 1


def test_frontier_state_potential():
    aux = {'dist': np.array([0., 4., 8., np.inf]), 'goal': np.zeros(4), 'utility': np.array([0, 0, 1, 1])}
    assert frontier_distance_potential(aux) == -abs(R_STEP) * 8 / NODE_RESOLUTION
    aux['goal'][1] = 1
    assert frontier_distance_potential(aux) == 0
    aux['goal'][:] = 0
    aux['utility'][:] = 0
    assert frontier_distance_potential(aux) == 0


@pytest.mark.parametrize('seed,max_steps,success', [(2, 40, True), (3, 4, False)])
def test_distance_reward_matches_discounted_potential(monkeypatch, seed, max_steps, success):
    import semantic_marl.rollout as rollout
    monkeypatch.setattr(rollout, 'USE_E2E_FEATURES', True)

    def episode(enabled):
        ep = Episode('maps/test/1.png', make_planner('nearest', rng=np.random.default_rng(0)),
                     n_agents=2, seed=seed, max_steps=max_steps, collect=True, prior_weight=.5,
                     potential_shaping=True, frontier_distance_shaping=enabled)
        observe = ep.map_round_and_observe
        states = []
        def record(step):
            obs = observe(step)
            states.append([frontier_distance_potential(aux) for _, aux in obs])
            return obs
        ep.map_round_and_observe = record
        metrics, data = ep.run()
        return metrics, data, np.array(states).T

    m, base, states = episode(False)
    m2, new, states2 = episode(True)
    assert bool(m['success']) == bool(m2['success']) == success
    np.testing.assert_array_equal(states, states2)
    if success:
        states[:, -1] = 0
    expected = GAMMA * states[:, 1:] - states[:, :-1]
    for w in (0., .5, 1.):
        diff = np.array([blend_reward(x['reward_parts'], w) - blend_reward(y['reward_parts'], w)
                         for x, y in zip(new, base)]).reshape(2, -1)
        np.testing.assert_allclose(diff, expected, atol=1e-10)
        discounted = diff @ (GAMMA ** np.arange(diff.shape[1]))
        np.testing.assert_allclose(discounted, -states[:, 0] + GAMMA ** diff.shape[1] * states[:, -1], atol=1e-10)
