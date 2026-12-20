"""
Evaluate the learned policy and/or the heuristic baselines on the test maps.

Every planner sees exactly the same episodes: the seed of an episode is the index of its map, and
the seed fixes room types, objects, start poses and targets.

Examples:
    python evaluate.py --planners nearest semantic --n-maps 100
    python evaluate.py --planners policy semantic --checkpoint runs/sem_marl/model/checkpoint.pth
    python evaluate.py --planners semantic --n-agents 2 4 8 --comm-drop 0.3 --gifs 3

Does the policy use semantics? Two test-time checks on a model trained with the semantic features:
    python evaluate.py --planners policy semantic --checkpoint ... --shuffle-rooms     # wrong room labels
    python evaluate.py --planners policy --checkpoint ... --zero-features prior room   # no semantic features
"""
import argparse
import csv
import os
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

import config as C

COLUMNS = ['planner', 'n_agents', 'fov', 'sensor_range', 'comm_drop', 'comm_delay', 'comm_range',
           'room_noise', 'obj_fn', 'obj_fp', 'semantic_fusion', 'map', 'success', 'spl',
           'steps', 'makespan_dist', 'total_dist', 'reach_dist', 'optimal_dist', 'first_seen_step', 'explored_rate',
           'belief_divergence', 'cells_sent', 'messages_sent', 'targets', 'room_shuffle', 'max_steps',
           'use_prior', 'use_room']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--planners', nargs='+', default=['nearest', 'semantic'], choices=['policy', 'nearest', 'semantic', 'utility', 'expected'])
    p.add_argument('--checkpoint', default=f'{C.MODEL_DIR}/checkpoint.pth')
    p.add_argument('--map-dir', default=C.TEST_MAP_DIR)
    p.add_argument('--n-maps', type=int, default=100)
    p.add_argument('--n-agents', type=int, nargs='+', default=[C.N_AGENTS])
    p.add_argument('--fov', type=float, default=C.FOV)
    p.add_argument('--sensor-range', type=float, default=C.SENSOR_RANGE)
    p.add_argument('--targets', type=int, default=C.TARGETS_PER_EPISODE)
    p.add_argument('--comm-range', type=float, default=C.COMM_RANGE)
    p.add_argument('--comm-drop', type=float, default=C.COMM_DROP_PROB)
    p.add_argument('--comm-delay', type=int, default=C.COMM_DELAY)
    p.add_argument('--room-noise', type=float, default=C.ROOM_NOISE_PROB)
    p.add_argument('--obj-fn', type=float, default=C.OBJ_FN_PROB)
    p.add_argument('--obj-fp', type=float, default=C.OBJ_FP_PROB)
    p.add_argument('--no-fusion', action='store_true', help='overwrite noisy packets instead of majority-count fusion')
    p.add_argument('--shuffle-rooms', action='store_true', default=C.ROOM_LABEL_SHUFFLE,
                   help='replace every room type with another one (same episodes, wrong semantics)')
    p.add_argument('--zero-features', nargs='+', default=[], choices=['prior', 'room'],
                   help='test-time ablation: zero these feature columns for a policy trained with them')
    p.add_argument('--success-mode', default=C.SUCCESS_MODE, choices=['reach', 'see'])
    p.add_argument('--max-steps', type=int, default=C.MAX_EPISODE_STEP)
    p.add_argument('--stochastic', action='store_true', help='sample policy actions instead of argmax')
    p.add_argument('--gifs', type=int, default=0, help='save a GIF for the first N episodes of each setting')
    p.add_argument('--gif-dir', default='results/gifs')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--out', default='results/eval.csv')
    return p.parse_args()


_NET_CACHE = {}


def _load_policy(path, zeroed=()):
    if path not in _NET_CACHE:
        import torch
        from semantic_marl.agent import NODE_INPUT_DIM, check_feature_flags
        from semantic_marl.model import PolicyNet
        torch.set_num_threads(1)
        ckpt = torch.load(path, map_location='cpu')
        aux = ckpt['policy_model'].get('aux_head.weight')  # trained with the auxiliary loss: the head is in the weights
        net = PolicyNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, 0 if aux is None else aux.shape[0])
        check_feature_flags(ckpt, path, zeroed)
        net.load_state_dict(ckpt['policy_model'])
        net.eval()
        _NET_CACHE[path] = net
    return _NET_CACHE[path]


def apply_checkpoint_flags(path):
    """Evaluate a checkpoint with the ablation switches it was trained with (E2a / E2b), whatever
    config.py says. Must run before any semantic_marl module is imported in this process; worker
    processes get the same values through fork (module state) or spawn (environment variables).
    The baselines do not read these switches, so they behave the same in every run."""
    import torch
    assert 'semantic_marl.agent' not in sys.modules, 'apply the checkpoint flags before importing semantic_marl'
    flags = torch.load(path, map_location='cpu').get('feature_flags')
    if flags is None:
        return None
    os.environ['SEMMARL_USE_PRIOR'] = '1' if flags['use_prior'] else '0'
    os.environ['SEMMARL_USE_ROOM'] = '1' if flags['use_room'] else '0'
    os.environ['SEMMARL_E2E'] = '1' if flags.get('e2e', False) else '0'  # checkpoints older than the flag: off
    C.USE_PRIOR_FEATURES = bool(flags['use_prior'])
    C.USE_ROOM_FEATURES = bool(flags['use_room'])
    C.USE_E2E_FEATURES = bool(flags.get('e2e', False))
    return flags


def zero_features(features):
    """Test-time ablation: switch feature columns off for a model trained with them. Same mechanism as
    apply_checkpoint_flags (environment variables reach spawned workers), so it must run after it and
    before any semantic_marl import."""
    assert 'semantic_marl.agent' not in sys.modules, 'zero the features before importing semantic_marl'
    if 'prior' in features:
        os.environ['SEMMARL_USE_PRIOR'] = '0'
        C.USE_PRIOR_FEATURES = False
    if 'room' in features:
        os.environ['SEMMARL_USE_ROOM'] = '0'
        C.USE_ROOM_FEATURES = False


def run_one(job):
    from semantic_marl.planners import make_planner
    from semantic_marl.rollout import Episode
    planner_name, map_path, seed, n_agents, a, record = job
    net = _load_policy(a['checkpoint'], tuple(a['zero_features'])) if planner_name == 'policy' else None
    planner = make_planner(planner_name, policy_net=net, greedy=not a['stochastic'], rng=np.random.default_rng(seed))
    semantic_fusion = C.SEMANTIC_FUSION and not a['no_fusion']
    ep = Episode(map_path, planner, n_agents=n_agents, fov=a['fov'], sensor_range=a['sensor_range'], n_targets=a['targets'],
                 comm_range=a['comm_range'], comm_drop=a['comm_drop'], comm_delay=a['comm_delay'],
                 room_noise=a['room_noise'], obj_fn=a['obj_fn'], obj_fp=a['obj_fp'], semantic_fusion=semantic_fusion,
                 success_mode=a['success_mode'], max_steps=a['max_steps'], seed=seed, record=record,
                 gif_dir=a['gif_dir'], episode_id=seed, room_shuffle=a['shuffle_rooms'])
    metrics, _ = ep.run()
    is_policy = planner_name == 'policy'  # the baselines do not read the feature switches
    metrics.update({'planner': planner_name, 'n_agents': n_agents, 'fov': a['fov'], 'sensor_range': a['sensor_range'],
                    'comm_drop': a['comm_drop'], 'comm_delay': a['comm_delay'], 'comm_range': a['comm_range'],
                    'room_noise': a['room_noise'], 'obj_fn': a['obj_fn'], 'obj_fp': a['obj_fp'],
                    'semantic_fusion': semantic_fusion, 'room_shuffle': bool(a['shuffle_rooms']),
                    'max_steps': a['max_steps'], 'use_prior': C.USE_PRIOR_FEATURES if is_policy else '',
                    'use_room': C.USE_ROOM_FEATURES if is_policy else ''})
    return metrics


def _safe_run(job):
    """run_one that returns the error text instead of raising, so the other jobs still finish."""
    try:
        return run_one(job)
    except Exception:
        return f'FAILED {job[:4]}:\n{traceback.format_exc()}'


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['planner'], r['n_agents']), []).append(r)
    lines = ['| planner | robots | episodes | success | SPL | steps | makespan (m) | first seen (step) | explored |',
             '|---|---|---|---|---|---|---|---|---|']
    for (planner, n), rs in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        g = lambda k: np.array([r[k] for r in rs], dtype=float)
        succ = g('success')
        mean_std = lambda v: f'{np.nanmean(v):.1f} ± {np.nanstd(v):.1f}'
        lines.append(f"| {planner} | {n} | {len(rs)} | {succ.mean():.2f} | {np.mean(g('spl')):.3f} | {mean_std(g('steps'))} | "
                     f"{mean_std(g('makespan_dist'))} | {mean_std(g('first_seen_step'))} | {np.mean(g('explored_rate')):.2f} |")
    return '\n'.join(lines)


def main():
    args = parse_args()
    if 'policy' in args.planners:
        flags = apply_checkpoint_flags(args.checkpoint)
        print(f'{args.checkpoint}: feature flags {flags}')
        if args.zero_features:
            zero_features(args.zero_features)
            print(f'test-time ablation: {args.zero_features} zeroed, policy sees use_prior={C.USE_PRIOR_FEATURES}, '
                  f'use_room={C.USE_ROOM_FEATURES}')
    elif args.zero_features:
        raise SystemExit('--zero-features only applies to the policy')
    if args.shuffle_rooms:
        print('room labels shuffled: every non-corridor room type is replaced by another one')
    maps = sorted((os.path.join(args.map_dir, f) for f in os.listdir(args.map_dir) if f.endswith('.png')),
                  key=lambda f: int(os.path.splitext(os.path.basename(f))[0]) if os.path.basename(f)[:-4].isdigit() else f)
    maps = maps[:args.n_maps]
    a = vars(args)
    jobs = []
    for n_agents in args.n_agents:
        for planner in args.planners:
            for i, m in enumerate(maps):
                jobs.append((planner, m, i + 1, n_agents, a, i < args.gifs))
    t = time.time()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    rows, failed = [], 0
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        # rows are written as they arrive: one failing episode must not lose the others
        if args.workers > 1:
            pool = Pool(args.workers)
            results = pool.imap(_safe_run, jobs, chunksize=1)
        else:
            results = map(_safe_run, jobs)
        for r in results:
            if isinstance(r, dict):
                rows.append(r)
                w.writerow(r)
                f.flush()
            else:
                failed += 1
                print(r, file=sys.stderr)
        if args.workers > 1:
            pool.close()
            pool.join()
    table = summarize(rows)
    print(table)
    print(f'\n{len(rows)} episodes ({failed} failed) in {time.time() - t:.0f}s, per-episode results in {args.out}')
    with open(os.path.splitext(args.out)[0] + '_summary.md', 'w', encoding='utf-8') as f:  # Windows default is cp1252
        f.write(table + '\n')


if __name__ == '__main__':
    main()
