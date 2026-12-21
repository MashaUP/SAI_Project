"""
Training: SAC (discrete) with centralized training and decentralized execution, as in MARVEL.

* Actor: one PolicyNet shared by all robots. At execution every robot runs its own copy on its own
  observation (built from its local map + messages).
* Critic: QNet with a privileged ground-truth graph (TRAIN_ALGO 2/3) and an attention decoder over
  the other robots' actions (TRAIN_ALGO 1/3, MAAC-style credit assignment). Only used in training.

Rollouts are collected by Ray workers (or in-process with --workers 0, handy for debugging and
for Windows). Usage:

    python train.py                       # full training with the values in config.py
    python train.py --workers 4           # fewer parallel workers
    python train.py --smoke               # 2-3 minute end-to-end check on CPU
    python train.py --run-name e2a --no-prior            # ablation E2a
    python train.py --run-name e2b --no-prior --no-room  # ablation E2b
    python train.py --run-name e4 --train-algo 0         # ablation E4 (plain SAC critic)
"""
import argparse
import os
import random
import sys
import time

# The ablation switches are module constants that every module, and every Ray worker, reads when it
# imports config. The CLI flags therefore become environment variables before anything imports config.
if '--no-prior' in sys.argv:
    os.environ['SEMMARL_USE_PRIOR'] = '0'
if '--no-room' in sys.argv:
    os.environ['SEMMARL_USE_ROOM'] = '0'
if '--e2e' in sys.argv:
    os.environ['SEMMARL_E2E'] = '1'

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import config as C
from semantic_marl.agent import NODE_INPUT_DIM, check_feature_flags, feature_flags
from semantic_marl.buffer import ReplayBuffer
from semantic_marl.model import PolicyNet, QNet
from semantic_marl.planners import PolicyPlanner
from semantic_marl.rollout import Episode
from semantic_marl.semantics import N_OBJECTS

METRICS = ['success', 'spl', 'steps', 'makespan_dist', 'explored_rate', 'first_seen_step']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=C.NUM_META_AGENT, help='0 = no Ray, run episodes in-process')
    p.add_argument('--episodes', type=int, default=1_000_000, help='stop after this many episodes')
    p.add_argument('--run-name', default=C.RUN_NAME)
    p.add_argument('--n-agents', type=int, default=C.N_AGENTS)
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
    p.add_argument('--batch-size', type=int, default=C.BATCH_SIZE)
    p.add_argument('--min-buffer', type=int, default=C.MINIMUM_BUFFER_SIZE)
    p.add_argument('--replay-size', type=int, default=C.REPLAY_SIZE)
    p.add_argument('--lr', type=float, default=C.LR)
    p.add_argument('--max-steps', type=int, default=C.MAX_EPISODE_STEP)
    p.add_argument('--resume', action='store_true', default=C.LOAD_MODEL)
    p.add_argument('--no-prior', action='store_true', help='ablation E2a: zero the room/target prior features (USE_PRIOR_FEATURES = False)')
    p.add_argument('--no-room', action='store_true', help='ablation E2b, with --no-prior: zero the room one-hot (USE_ROOM_FEATURES = False)')
    p.add_argument('--e2e', action='store_true',
                   help='end-to-end semantics: raw observations (frontier cells per room type, objects seen) instead of the '
                        'hand-written prior features; novel-area reward with the prior annealed away (--prior-anneal)')
    p.add_argument('--prior-anneal', type=int, default=C.PRIOR_REWARD_ANNEAL,
                   help='--e2e: episodes over which the prior weight in the novel-area reward falls from 1 to 0')
    p.add_argument('--aux-weight', type=float, default=C.AUX_LOSS_WEIGHT,
                   help='weight of the auxiliary loss: predict the object categories in the true room of every node (0 = off)')
    p.add_argument('--aux-anneal', type=int, default=0,
                   help='episodes over which auxiliary weight falls linearly to zero (0 = constant)')
    p.add_argument('--frontier-distance-shaping', action='store_true',
                   help='add a discounted local frontier-distance potential')
    p.add_argument('--target-reward', type=float, default=C.R_TARGET_REACHED,
                   help='team reward when a target is reached (--e2e runs: 50 makes ending the episode worth more than exploring on)')
    p.add_argument('--room-weight', type=float, default=C.W_TARGET_ROOM,
                   help='--e2e: reward for novel free cells in a room that really holds an unseen target (ground truth, reward only)')
    p.add_argument('--explore-final', type=float, default=C.W_EXPLORE_FINAL,
                   help='--e2e: the weight of the MARVEL exploration terms falls from W_EXPLORE to this value with the prior weight')
    p.add_argument('--explore-off-when-known', action='store_true', default=C.EXPLORE_OFF_WHEN_KNOWN,
                   help='--e2e: no exploration, coverage or room reward once every remaining target has been seen')
    p.add_argument('--potential-shaping', action='store_true', default=C.POTENTIAL_SHAPING,
                   help='--e2e: potential-based shaping of the novel-area, room and team frontier rewards (cannot change the '
                        'optimal policy); not with --explore-off-when-known')
    p.add_argument('--resume-from', default=None, metavar='PATH',
                   help='like --resume but the first time start from this checkpoint (all the same checks) and write to runs/<run-name>; '
                        'once that run has a checkpoint of its own, continue from it; the episode counter continues')
    p.add_argument('--gpu-mem-fraction', type=float, default=C.GPU_MEMORY_FRACTION,
                   help='cap on the share of GPU memory PyTorch may use, e.g. 0.8 on an 8 GB laptop GPU under Windows')
    p.add_argument('--train-algo', type=int, default=C.TRAIN_ALGO, choices=[0, 1, 2, 3],
                   help='critic: 0 plain SAC, 1 + attentive critic, 2 + privileged GT graph, 3 both (E1). E4 uses 0')
    p.add_argument('--cpu', action='store_true', help='force the learner on CPU')
    p.add_argument('--seed', type=int, default=0,
                   help='changes network initialization, action and replay sampling, map order and training buildings')
    p.add_argument('--smoke', action='store_true', help='tiny end-to-end run to check the pipeline')
    args = p.parse_args()
    if args.potential_shaping and not args.e2e:
        p.error('--potential-shaping needs --e2e')
    if args.potential_shaping and args.explore_off_when_known:
        p.error('--potential-shaping and --explore-off-when-known do not mix')
    if args.aux_anneal < 0:
        p.error('--aux-anneal must be nonnegative')
    if args.frontier_distance_shaping and not args.potential_shaping:
        p.error('--frontier-distance-shaping requires --potential-shaping')
    if args.smoke:
        args.workers = min(args.workers, 2)
        args.episodes = 6
        args.batch_size = 16
        args.min_buffer = 32
        args.max_steps = 12
        args.run_name = 'smoke'
    return args


def episode_kwargs(args):
    return dict(n_agents=args.n_agents, fov=args.fov, sensor_range=args.sensor_range, n_targets=args.targets,
                comm_range=args.comm_range, comm_drop=args.comm_drop, comm_delay=args.comm_delay,
                room_noise=args.room_noise, obj_fn=args.obj_fn, obj_fp=args.obj_fp,
                semantic_fusion=C.SEMANTIC_FUSION and not args.no_fusion, max_steps=args.max_steps,
                aux_labels=args.aux_weight > 0, target_reward=args.target_reward, room_weight=args.room_weight,
                explore_off_when_known=args.explore_off_when_known, potential_shaping=args.potential_shaping,
                frontier_distance_shaping=args.frontier_distance_shaping)


def map_list(directory):
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.png'))


# Episode seeds of different --seed values must never meet, or two "independent" runs share buildings.
SEED_STRIDE = 1_000_000


def map_order(seed, n_maps):
    """Order in which training episodes visit the maps. Seed 0 keeps the original order (the runs in results/),
    another seed visits the same maps in its own order."""
    return np.arange(n_maps) if seed == 0 else np.random.default_rng(seed).permutation(n_maps)


def episode_seed(seed, episode_number):
    """Seed of the building, targets, start poses and action sampling of one training episode.
    Seed 0 keeps the episode number, as in the runs in results/."""
    return episode_number + seed * SEED_STRIDE


class Runner:
    """Collects one episode with the current policy weights."""

    def __init__(self, worker_id, kwargs, maps, gif_dir, device='cpu', seed=0):
        self.worker_id = worker_id
        self.seed = seed
        self.kwargs = kwargs
        self.maps = maps
        self.map_order = map_order(seed, len(maps))
        self.gif_dir = gif_dir
        self.device = torch.device(device)
        aux_objects = N_OBJECTS if kwargs.get('aux_labels') else 0  # the learner's weights include the auxiliary head
        self.net = PolicyNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, aux_objects).to(self.device)
        self.net.eval()

    def job(self, weights, episode_number):
        self.net.load_state_dict(weights)
        seed = episode_seed(self.seed, episode_number)
        # workers have their own torch RNG: seed it per episode so that --seed makes the action sampling repeatable
        torch.manual_seed(seed)
        record = episode_number % C.SAVE_GIF_INTERVAL == 0
        map_path = self.maps[self.map_order[episode_number % len(self.maps)]]
        episode = Episode(map_path, PolicyPlanner(self.net, greedy=False), seed=seed, collect=True,
                          record=record, gif_dir=self.gif_dir, device=self.device, episode_id=episode_number, **self.kwargs)
        metrics, data = episode.run()
        return data, metrics, {'id': self.worker_id, 'episode': episode_number, 'feature_flags': feature_flags()}


def run_critic(q, state):
    """Run a critic on the size-sorted chunks of ReplayBuffer.sample and restore the batch order."""
    chunks, inverse = state
    if len(chunks) == 1:
        return q(*chunks[0])
    return torch.cat([q(*c) for c in chunks])[inverse]


def prior_weight(episode, anneal):
    """--e2e: weight of the hand-written prior in the novel-area reward, 1 at the start, 0 after `anneal` episodes."""
    return max(0.0, 1.0 - episode / anneal) if anneal > 0 else 0.0


def explore_weight(episode, anneal, final=C.W_EXPLORE_FINAL):
    """--e2e: weight of the MARVEL exploration terms, W_EXPLORE at the start and `final` once the prior weight is 0."""
    return final + (C.W_EXPLORE - final) * prior_weight(episode, anneal)


def auxiliary_weight(episode, initial, anneal):
    return initial * prior_weight(episode, anneal) if anneal > 0 else initial


def aux_terms(logits, labels, padding_mask):
    """Auxiliary loss on the policy's node embeddings: binary cross-entropy and accuracy over the real nodes only
    (padding_mask: 1 = padded, shape (b, 1, n))."""
    real = (~padding_mask.squeeze(1)).unsqueeze(-1).float()
    count = real.sum() * logits.shape[-1]
    bce = (F.binary_cross_entropy_with_logits(logits, labels, reduction='none') * real).sum() / count
    accuracy = (((logits > 0).float() == labels).float() * real).sum() / count
    return bce, accuracy


def sac_update(batch, policy, q1, q2, q1_target, q2_target, opts, log_alpha, entropy_target, aux_weight=0.0):
    """One discrete-SAC step on a replay batch. `opts` = (policy, q1, q2, alpha) optimizers.
    aux_weight > 0: the batch carries 'aux_labels' (ReplayBuffer.sample(extras=True)) and the policy loss gets the
    auxiliary term. Returns the values logged to TensorBoard (two more with the auxiliary loss)."""
    policy_opt, q1_opt, q2_opt, alpha_opt = opts
    obs, next_obs, state, next_state, action, reward, done, *extra = batch

    # One forward serves the policy loss (detached) and both critic losses: no critic parameter changes
    # between the two uses, so the old second forward gave exactly the same values.
    q1_out, q2_out = run_critic(q1, state), run_critic(q2, state)
    q_values = torch.min(q1_out, q2_out).detach()
    if extra:
        logp, aux_logits = policy.forward_with_aux(*obs)
    else:
        logp = policy(*obs)
    alpha = log_alpha.exp().detach()
    policy_loss = torch.sum(logp.exp().unsqueeze(2) * (alpha * logp.unsqueeze(2) - q_values), dim=1).mean()
    total_loss = policy_loss
    if extra:
        aux_bce, aux_accuracy = aux_terms(aux_logits, extra[0]['aux_labels'], obs[1])
        if aux_weight > 0:
            total_loss = policy_loss + aux_weight * aux_bce
    policy_opt.zero_grad()
    total_loss.backward()
    policy_grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=100)
    policy_opt.step()

    with torch.no_grad():
        next_logp = policy(*next_obs)
        next_q = torch.min(run_critic(q1_target, next_state), run_critic(q2_target, next_state))
        value_next = torch.sum(next_logp.unsqueeze(2).exp() * (next_q - log_alpha.exp() * next_logp.unsqueeze(2)), dim=1).unsqueeze(1)
        target_q = reward + C.GAMMA * (1 - done) * value_next

    mse = nn.MSELoss()
    q1_loss = mse(torch.gather(q1_out, 1, action), target_q)
    q1_opt.zero_grad()
    q1_loss.backward()
    q_grad = torch.nn.utils.clip_grad_norm_(q1.parameters(), max_norm=20000)
    q1_opt.step()
    q2_loss = mse(torch.gather(q2_out, 1, action), target_q)
    q2_opt.zero_grad()
    q2_loss.backward()
    torch.nn.utils.clip_grad_norm_(q2.parameters(), max_norm=20000)
    q2_opt.step()

    entropy = (logp.detach() * logp.detach().exp()).sum(dim=-1)
    alpha_loss = -(log_alpha * (entropy + entropy_target)).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    stats = [reward.mean().item(), value_next.mean().item(), policy_loss.item(), q1_loss.item(), -entropy.mean().item(),
             policy_grad.item(), q_grad.item(), log_alpha.item(), alpha_loss.item()]
    if extra:
        stats += [aux_bce.item(), aux_accuracy.item()]
    return stats


def guarded_update(sample, update, tries=3):
    """One SAC update that survives CUDA out of memory. A batch that happens to hold many large graphs can
    exceed the GPU memory cap (seen on an 8 GB laptop GPU); the batch is then dropped, the cache freed and
    another batch drawn. Returns (stats or None, number of dropped batches)."""
    dropped = 0
    for _ in range(tries):
        stats = None
        try:
            stats = update(sample())
        except torch.cuda.OutOfMemoryError:
            pass  # leave the except block first: its traceback still holds the failed batch and graph
        if stats is not None:
            return stats, dropped
        dropped += 1
        torch.cuda.empty_cache()
    return None, dropped


def save_checkpoint(ckpt, path):
    """Write to a temporary file first: a Ctrl-C during the write must not destroy the only checkpoint."""
    torch.save(ckpt, path + '.tmp')
    os.replace(path + '.tmp', path)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model_dir = f'runs/{args.run_name}/model'
    log_dir = f'runs/{args.run_name}/tb'
    gif_dir = f'runs/{args.run_name}/gifs'
    for d in (model_dir, log_dir, gif_dir):
        os.makedirs(d, exist_ok=True)

    device = torch.device('cuda' if (C.USE_GPU_GLOBAL and torch.cuda.is_available() and not args.cpu) else 'cpu')
    if device.type == 'cuda' and args.gpu_mem_fraction:
        # Batches have different graph sizes, so PyTorch's cache of GPU blocks keeps growing. Under Windows a
        # full GPU does not raise an error: the driver moves memory to system RAM and every update gets about
        # ten times slower. With a cap PyTorch frees and reuses its cache instead. Same maths, same results.
        gpu_index = device.index if device.index is not None else torch.cuda.current_device()  # the API wants an index
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction, gpu_index)
        print(f'GPU memory capped at {args.gpu_mem_fraction:.0%} of {torch.cuda.get_device_properties(gpu_index).total_memory / 2**30:.1f} GB')
    print(f'Learner on {device}. Node features: {NODE_INPUT_DIM}. Agents: {args.n_agents}. '
          f'Feature flags: {feature_flags()}. TRAIN_ALGO: {args.train_algo}. Seed: {args.seed}.')
    if args.e2e or args.aux_weight > 0:
        print(f'e2e {args.e2e}: prior weight in the reward falls to 0 over {args.prior_anneal} episodes. Aux loss weight: {args.aux_weight}')

    use_gt = args.train_algo in (2, 3)
    use_agents = args.train_algo in (1, 3)
    policy = PolicyNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, N_OBJECTS if args.aux_weight > 0 else 0).to(device)
    q1 = QNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, args.train_algo).to(device)
    q2 = QNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, args.train_algo).to(device)
    q1_target = QNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, args.train_algo).to(device)
    q2_target = QNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, args.train_algo).to(device)
    log_alpha = torch.tensor([-2.0], device=device, requires_grad=True)
    policy_opt = optim.Adam(policy.parameters(), lr=args.lr)
    q1_opt = optim.Adam(q1.parameters(), lr=args.lr)
    q2_opt = optim.Adam(q2.parameters(), lr=args.lr)
    alpha_opt = optim.Adam([log_alpha], lr=C.ALPHA_LR)
    opts = (policy_opt, q1_opt, q2_opt, alpha_opt)
    entropy_target = C.TARGET_ENTROPY_SCALE * (-np.log(1 / C.K_SIZE))

    episode = 0
    resume_path = f'{model_dir}/checkpoint.pth'
    if args.resume_from and not os.path.exists(resume_path):
        resume_path = args.resume_from  # first chunk of a new run; later chunks (or a restart) continue the run's own checkpoint
    if (args.resume or args.resume_from) and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        check_feature_flags(ckpt, resume_path)
        if ckpt.get('train_algo', 3) != args.train_algo:  # checkpoints older than this key were all TRAIN_ALGO 3
            raise ValueError(f"{resume_path} was trained with TRAIN_ALGO {ckpt.get('train_algo', 3)}, "
                             f'not {args.train_algo}: use the same --train-algo or another --run-name')
        if ckpt.get('seed', 0) != args.seed:  # checkpoints older than this key were all seed 0
            raise ValueError(f"{resume_path} was trained with --seed {ckpt.get('seed', 0)}, "
                             f'not {args.seed}: use the same --seed or another --run-name')
        for key, value in (('aux_weight', args.aux_weight), ('prior_anneal', args.prior_anneal if args.e2e else None),
                           ('potential_shaping', args.potential_shaping), ('aux_anneal', args.aux_anneal),
                           ('frontier_distance_shaping', args.frontier_distance_shaping)):
            if value is not None and (key in ckpt or key in ('aux_anneal', 'frontier_distance_shaping')) and ckpt.get(key, 0) != value:  # the e2e flag itself is checked with the feature flags
                raise ValueError(f"{resume_path} was trained with {key} {ckpt[key]}, not {value}: "
                                 f'use the same value or another --run-name')
        if args.aux_weight > 0 and ckpt.get('aux_weight', 0.0) == 0:
            raise ValueError(f'{resume_path} was trained without the auxiliary loss: use another --run-name')
        policy.load_state_dict(ckpt['policy_model'])
        q1.load_state_dict(ckpt['q_net1_model'])
        q2.load_state_dict(ckpt['q_net2_model'])
        with torch.no_grad():
            log_alpha.copy_(ckpt['log_alpha'].to(device))
        policy_opt.load_state_dict(ckpt['policy_optimizer'])
        q1_opt.load_state_dict(ckpt['q_net1_optimizer'])
        q2_opt.load_state_dict(ckpt['q_net2_optimizer'])
        alpha_opt.load_state_dict(ckpt['log_alpha_optimizer'])
        episode = ckpt['episode']
        print(f'Resumed from {resume_path} at episode {episode}')
    elif args.resume_from:
        raise FileNotFoundError(f'--resume-from {args.resume_from}: no such checkpoint')
    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())
    q1_target.eval()
    q2_target.eval()

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir)
    if C.USE_WANDB:
        import wandb
        wandb.init(project='semantic-marl', name=args.run_name, config=vars(args))

    maps = map_list(C.TRAIN_MAP_DIR)
    kwargs = episode_kwargs(args)
    cpu_weights = lambda: {k: v.detach().cpu() for k, v in policy.state_dict().items()}

    # ------------------------------------------------------------------ rollout workers
    if args.workers > 0:
        import ray
        # pass the ablation switches explicitly: workers must build the same observations as the learner
        env_vars = {k: os.environ[k] for k in ('SEMMARL_USE_PRIOR', 'SEMMARL_USE_ROOM', 'SEMMARL_E2E') if k in os.environ}
        ray.init(ignore_reinit_error=True, runtime_env={'env_vars': env_vars} if env_vars else None)
        RemoteRunner = ray.remote(num_cpus=1)(Runner)
        runners = [RemoteRunner.remote(i, kwargs, maps, gif_dir, seed=args.seed) for i in range(args.workers)]
        weights_ref = ray.put(cpu_weights())
        jobs = []
        for r in runners:
            episode += 1
            jobs.append(r.job.remote(weights_ref, episode))

        def next_results():
            nonlocal jobs, episode
            done_ids, jobs = ray.wait(jobs)
            out = ray.get(done_ids)
            for _, _, info in out:
                episode += 1
                jobs.append(runners[info['id']].job.remote(weights_ref, episode))
            return out
    else:
        local = Runner(0, kwargs, maps, gif_dir, seed=args.seed)

        def next_results():
            nonlocal episode
            episode += 1
            return [local.job(cpu_weights(), episode)]

    buffer = ReplayBuffer(args.replay_size)
    perf = {k: [] for k in METRICS}
    train_log = []
    update_times = []
    oom_drops = 0
    updates = 0
    t_start = time.time()
    episodes_done = 0
    try:
        while episodes_done < args.episodes:
            results = next_results()
            for data, metrics, info in results:
                if info['feature_flags'] != feature_flags():
                    raise RuntimeError(f"worker built observations with {info['feature_flags']}, learner has {feature_flags()}")
                buffer.extend(data)
                episodes_done += 1
                for k in METRICS:
                    perf[k].append(metrics[k])
                print(f"ep {info['episode']:6d} | worker {info['id']} | success {metrics['success']:.0f} | steps {metrics['steps']:3d}"
                      f" | buffer {len(buffer)} | {time.time() - t_start:7.0f}s")

            if len(buffer) >= args.min_buffer:
                last_stats = None
                for _ in range(C.UPDATES_PER_EPISODE):
                    t_update = time.time()
                    stats, dropped = guarded_update(
                        lambda: buffer.sample(args.batch_size, device, use_gt, use_agents, extras=args.aux_weight > 0,
                                              prior_weight=prior_weight(episode, args.prior_anneal) if args.e2e else None,
                                              explore_weight=explore_weight(episode, args.prior_anneal, args.explore_final)),
                        lambda batch: sac_update(batch, policy, q1, q2, q1_target, q2_target, opts, log_alpha, entropy_target,
                                                 auxiliary_weight(episode, args.aux_weight, args.aux_anneal)))
                    if dropped:
                        oom_drops += dropped
                        print(f'CUDA out of memory on a batch of large graphs: dropped {dropped} batch(es), {oom_drops} so far')
                    if stats is None:
                        continue
                    update_times.append(time.time() - t_update)  # stats holds .item() values: the GPU is synchronized
                    last_stats = stats

                    updates += 1
                    if updates % C.TARGET_UPDATE_INTERVAL == 0:
                        q1_target.load_state_dict(q1.state_dict())
                        q2_target.load_state_dict(q2.state_dict())

                if last_stats is not None:
                    train_log.append(last_stats)
                if args.workers > 0:
                    weights_ref = ray.put(cpu_weights())

            if len(train_log) >= C.SUMMARY_WINDOW or (args.smoke and train_log):
                names = ['Losses/Reward', 'Losses/Value', 'Losses/Policy', 'Losses/Q1', 'Losses/Entropy', 'Losses/PolicyGrad',
                         'Losses/QGrad', 'Losses/LogAlpha', 'Losses/AlphaLoss']
                if args.aux_weight > 0:
                    names += ['Losses/aux_bce', 'Losses/aux_acc']
                    writer.add_scalar('Losses/aux_weight', auxiliary_weight(episode, args.aux_weight, args.aux_anneal), episode)
                if args.e2e:
                    writer.add_scalar('Reward/prior_weight', prior_weight(episode, args.prior_anneal), episode)
                    writer.add_scalar('Reward/explore_weight', explore_weight(episode, args.prior_anneal, args.explore_final), episode)
                for name, value in zip(names, np.nanmean(np.array(train_log), axis=0)):
                    writer.add_scalar(name, value, episode)
                if update_times:
                    writer.add_scalar('Speed/update_seconds', float(np.mean(update_times)), episode)
                    update_times = []
                writer.add_scalar('Speed/oom_dropped_batches', oom_drops, episode)
                if device.type == 'cuda':
                    writer.add_scalar('Speed/gpu_reserved_gb', torch.cuda.memory_reserved(device) / 2**30, episode)
                for k in METRICS:
                    vals = np.array(perf[k], dtype=float)
                    if np.any(np.isfinite(vals)):
                        writer.add_scalar(f'Perf/{k}', float(np.nanmean(vals)), episode)
                if args.smoke:
                    print('  losses:', {n.split('/')[1]: round(float(v), 4) for n, v in zip(names, np.nanmean(np.array(train_log), axis=0))})
                train_log = []
                perf = {k: [] for k in METRICS}

            if episodes_done % C.SAVE_INTERVAL == 0 or episodes_done >= args.episodes:
                ckpt = {'policy_model': policy.state_dict(), 'q_net1_model': q1.state_dict(), 'q_net2_model': q2.state_dict(),
                        'log_alpha': log_alpha.detach().cpu(), 'policy_optimizer': policy_opt.state_dict(),
                        'q_net1_optimizer': q1_opt.state_dict(), 'q_net2_optimizer': q2_opt.state_dict(),
                        'log_alpha_optimizer': alpha_opt.state_dict(), 'episode': episode, 'node_input_dim': NODE_INPUT_DIM,
                        'feature_flags': feature_flags(), 'train_algo': args.train_algo, 'seed': args.seed,
                        'aux_weight': args.aux_weight, 'prior_anneal': args.prior_anneal,
                        # informational: changing the reward on --resume-from is the point, so these are never checked
                        'target_reward': args.target_reward, 'room_weight': args.room_weight,
                        'explore_final': args.explore_final, 'explore_off_when_known': args.explore_off_when_known,
                        'potential_shaping': args.potential_shaping, 'aux_anneal': args.aux_anneal,
                        'frontier_distance_shaping': args.frontier_distance_shaping}
                save_checkpoint(ckpt, f'{model_dir}/checkpoint.pth')
                print(f'saved checkpoint at episode {episode} ({updates} updates)')
    except KeyboardInterrupt:
        print('Interrupted')
    finally:
        if args.workers > 0:
            import ray
            ray.shutdown()
        writer.close()


if __name__ == '__main__':
    main()
