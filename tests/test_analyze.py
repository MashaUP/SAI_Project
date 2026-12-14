"""Tests of the report analysis (scripts/analyze.py): statistics, setting detection and file loading.

Run with:  python -m pytest -q tests
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))

import analyze  # noqa: E402

COLUMNS = ['planner', 'n_agents', 'fov', 'sensor_range', 'comm_drop', 'comm_delay', 'comm_range', 'room_noise', 'obj_fn',
           'obj_fp', 'semantic_fusion', 'map', 'success', 'spl', 'steps', 'makespan_dist', 'total_dist', 'reach_dist',
           'optimal_dist', 'first_seen_step', 'explored_rate', 'belief_divergence', 'cells_sent', 'messages_sent',
           'targets', 'room_shuffle']


def episode(planner, map_id, steps, n_agents=4, drop=0.0, delay=0, success=1.0):
    return {'planner': planner, 'n_agents': n_agents, 'fov': 120, 'sensor_range': 10, 'comm_drop': drop,
            'comm_delay': delay, 'comm_range': '', 'room_noise': 0.0, 'obj_fn': 0.0, 'obj_fp': 0.0,
            'semantic_fusion': True, 'map': map_id, 'success': success, 'spl': 10 / max(steps, 10), 'steps': steps,
            'makespan_dist': 1, 'total_dist': 4 * steps, 'reach_dist': 1, 'optimal_dist': 1, 'first_seen_step': 1,
            'explored_rate': 0.3, 'belief_divergence': 0, 'cells_sent': 0, 'messages_sent': 0, 'targets': '[5]',
            'room_shuffle': False}


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_holm_matches_hand_computation():
    adjusted = analyze.holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adjusted, [0.04, 0.09, 0.09, 0.5])


def test_mean_difference_interval_and_permutation_test():
    rng = np.random.default_rng(1)
    shifted = rng.normal(-3, 2, 100)
    mean, lo, hi, p = analyze.mean_difference(shifted)
    assert lo < mean < hi < 0 and p < 0.001
    _, lo, hi, p = analyze.mean_difference(rng.normal(0, 2, 100))
    assert lo < 0 < hi and p > 0.05
    assert analyze.mean_difference(np.zeros(20))[3] == 1.0


def test_setting_detection_follows_eval_suite():
    row = {k: str(v) for k, v in episode('semantic', 1, 10, drop=0.5, delay=2).items()}
    assert analyze.setting_of(row) == 'drop05_delay2'
    row = {k: str(v) for k, v in episode('semantic', 1, 10, n_agents=8).items()}
    assert analyze.setting_of(row) == 'n8'
    row['sensor_range'] = '5'  # not a report setting
    assert analyze.setting_of(row) is None
    assert analyze.Results.tag_of('e1_pc_drop05_delay2') == 'e1_pc'
    assert analyze.Results.tag_of('baselines') is None


def test_results_pair_policy_with_baseline_of_the_same_file(tmp_path):
    # the policy is 2 steps faster on every map; another file holds different semantic episodes
    write(tmp_path / 'demo_ideal.csv', [episode('policy', m, 10 + m) for m in range(10)]
          + [episode('semantic', m, 12 + m) for m in range(10)])
    write(tmp_path / 'baselines.csv', [episode('semantic', m, 30 + m) for m in range(10)])
    res = analyze.Results(str(tmp_path))
    assert res.policies() == ['demo']
    assert res.conflicts and res.conflicts[0][:2] == ('semantic', 'ideal')

    class Args:
        results, runs, out, reference, no_training = str(tmp_path), str(tmp_path), str(tmp_path / 'out'), 'demo', True
        budget = None
    a = analyze.Analysis(Args())
    a.compute_comparisons()
    c = a.cmp['policy_vs_semantic'][('demo', 'ideal')]
    assert np.isclose(c['steps']['mean'], -2.0) and c['steps']['less'] == 1.0


def test_budget_turns_late_successes_into_failures(tmp_path):
    write(tmp_path / 'demo_ideal.csv', [episode('policy', m, 10 * m + 5) for m in range(1, 5)])  # 15, 25, 35, 45 steps
    res = analyze.Results(str(tmp_path), budget=30)
    eps = res.get('demo', 'ideal')
    assert [eps[m]['success'] for m in range(1, 5)] == [1.0, 1.0, 0.0, 0.0]
    assert [eps[m]['steps'] for m in range(1, 5)] == [15, 25, 30, 30]
    assert eps[3]['spl'] == 0.0 and eps[1]['spl'] > 0


def test_semantics_checks_pair_the_same_planner_and_the_zeroed_variant(tmp_path):
    rows = lambda planner, offset, shuffle=False: [dict(episode(planner, m, 10 + m + offset), room_shuffle=shuffle)
                                                   for m in range(10)]
    write(tmp_path / 'demo_ideal.csv', rows('policy', 0) + rows('semantic', 5))
    write(tmp_path / 'demo_shuffled.csv', rows('policy', 1, True) + rows('semantic', 9, True))
    write(tmp_path / 'demo_zsem_ideal.csv', rows('policy', 3))

    class Args:
        results, runs, out, reference, no_training = str(tmp_path), str(tmp_path), str(tmp_path / 'out'), 'demo', True
        budget = None
    a = analyze.Analysis(Args())
    assert a.policies == ['demo'] and a.variants == ['demo_zsem']
    a.compute_comparisons()
    sem = a.cmp['semantics']
    assert np.isclose(sem[('shuffled', 'demo', 'ideal')]['steps']['mean'], 1.0)
    assert np.isclose(sem[('shuffled', 'semantic', 'ideal')]['steps']['mean'], 4.0)
    assert np.isclose(sem[('zeroed', 'demo_zsem', 'ideal')]['steps']['mean'], 3.0)
    assert ('demo_zsem', 'ideal') not in a.cmp['policy_vs_semantic']
