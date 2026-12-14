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


def test_seed_tags_and_labels():
    assert analyze.seed_of('e2a_s1') == ('e2a', 1) and analyze.seed_of('e1_pc') == ('e1_pc', 0)
    assert analyze.seed_of('e1_pc_s1_zsem') == ('e1_pc_s1_zsem', 0)
    assert analyze.test_variant('e1_pc_s1_zsem') == ('e1_pc_s1', 'zsem')
    m = analyze.method('e2a_s1')
    assert m.color == analyze.METHODS['e2a'].color and m.label.endswith('seed 1')


def test_second_seeds_are_paired_seed_by_seed_and_pooled(tmp_path):
    # full model and one ablation, two seeds each; every file holds the same semantic baseline episodes
    sem = [episode('semantic', m, 20 + m) for m in range(10)]
    policy = lambda offset: [episode('policy', m, offset + m) for m in range(10)]
    write(tmp_path / 'full_ideal.csv', policy(10) + sem)
    write(tmp_path / 'full_s1_ideal.csv', policy(12) + sem)
    write(tmp_path / 'abl_ideal.csv', policy(11) + sem)
    write(tmp_path / 'abl_s1_ideal.csv', policy(15) + sem)
    write(tmp_path / 'full_zsem_ideal.csv', policy(13))
    write(tmp_path / 'full_s1_zsem_ideal.csv', policy(13))

    class Args:
        results, runs, out, reference, no_training = str(tmp_path), str(tmp_path), str(tmp_path / 'out'), 'full', True
        budget = None
    a = analyze.Analysis(Args())
    # the main analysis stays on the first seed
    assert sorted(a.policies) == ['abl', 'full'] and a.variants == ['full_zsem']
    assert a.multi_seed == ['full', 'abl'] and a.seed_list == [0, 1]
    a.compute_comparisons()
    assert set(a.cmp['ablation']) == {('abl', 'ideal')}
    assert ('full_s1', 'ideal') not in a.cmp['policy_vs_semantic']
    assert {k[1] for k in a.cmp['semantics']} == {'full_zsem'}
    # seed k meets seed k; pooled = per-episode difference averaged over the seeds
    a.compute_seed_comparisons()
    c = a.seed_cmp[('ablation', 'abl', 'ideal')]
    assert np.isclose(c[0]['steps']['mean'], 1) and np.isclose(c[1]['steps']['mean'], 3)
    assert np.isclose(c['pooled']['steps']['mean'], 2) and 'p_holm' in c['pooled']['steps']
    assert np.isclose(a.seed_cmp[('policy_vs_semantic', 'full', 'ideal')]['pooled']['steps']['mean'], -9)
    c = a.seed_cmp[('zeroed', 'full_zsem', 'ideal')]
    assert np.isclose(c[0]['steps']['mean'], 3) and np.isclose(c[1]['steps']['mean'], 1)
    assert any(r['family'] == 'ablation (seeds pooled)' for r in a.paired_rows)


def test_long_latex_tables_are_split_between_whole_groups():
    interval, plain = ['x', '+1.0 [0.0, +2.0]'], ['x', '1']
    blocks = [('A', [interval] * 3), ('B', [interval] * 3), ('C', [plain] * 10)]
    chunks = analyze.tex_chunks(blocks, 8)
    # a group of 1 + 3 x 2 lines fills a float of 8; a group longer than a float is split, title repeated
    assert [[(t, len(r)) for t, r in c] for c in chunks] == [[('A', 3)], [('B', 3)], [('C', 7)], [('C', 3)]]
    assert analyze.tex_chunks([(None, [plain] * 5)], 46) == [[(None, [plain] * 5)]]
