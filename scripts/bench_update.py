"""Time one SAC update (sample + sac_update) on a real replay batch, to size a GPU training budget.

Usage, from the repository root: python scripts/bench_update.py [device] [cpu threads] [batch size] [critic chunks]
e.g. python scripts/bench_update.py cuda 8 128 4 (defaults: cpu, 6, BATCH_SIZE and CRITIC_CHUNKS of config.py)
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, '.')
import config as C  # noqa: E402
from semantic_marl.agent import NODE_INPUT_DIM  # noqa: E402
from semantic_marl.buffer import ReplayBuffer  # noqa: E402
from semantic_marl.model import PolicyNet, QNet  # noqa: E402
from train import Runner, episode_kwargs, map_list, parse_args, sac_update  # noqa: E402

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else C.BATCH_SIZE
chunks = int(sys.argv[4]) if len(sys.argv) > 4 else C.CRITIC_CHUNKS
sys.argv = ['train.py']
args = parse_args()
runner = Runner(0, episode_kwargs(args), map_list(C.TRAIN_MAP_DIR), 'runs/bench_gifs', seed=0)
buffer = ReplayBuffer(100000)
t = time.time()
ep = 0
while len(buffer) < 600:
    data, metrics, _ = runner.job(runner.net.state_dict(), ep)
    buffer.extend(data)
    ep += 1
print(f'collected {len(buffer)} transitions in {ep} episodes, {time.time() - t:.0f}s (1 process)')

policy = PolicyNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN).to(device)
qs = [QNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, C.TRAIN_ALGO).to(device) for _ in range(4)]
log_alpha = torch.tensor([-2.0], device=device, requires_grad=True)
opts = (torch.optim.Adam(policy.parameters(), 1e-5), torch.optim.Adam(qs[0].parameters(), 1e-5),
        torch.optim.Adam(qs[1].parameters(), 1e-5), torch.optim.Adam([log_alpha], 1e-4))
use_gt, use_agents = C.TRAIN_ALGO in (2, 3), C.TRAIN_ALGO in (1, 3)
ent = C.TARGET_ENTROPY_SCALE * (-np.log(1 / C.K_SIZE))

times_s, times_u = [], []
for i in range(6):
    t0 = time.time()
    batch = buffer.sample(batch_size, device, use_gt, use_agents, chunks=chunks)
    t1 = time.time()
    sac_update(batch, policy, *qs, opts, log_alpha, ent)
    t2 = time.time()
    if i:  # first call includes warm-up
        times_s.append(t1 - t0)
        times_u.append(t2 - t1)
print(f'batch {batch_size}, critic chunks {chunks}: sample {np.mean(times_s):.2f}s, update {np.mean(times_u):.2f}s on {device}')
if device.type == 'cuda':
    print(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
