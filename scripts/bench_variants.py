"""Time variants of the SAC update on one replay buffer: fused attention (SDPA), shared critic
forward, critic batch bucketed by graph size, fp16 autocast. Run from the repo root.

    python scripts/bench_variants.py cuda 2 base sdpa share+sdpa+chunk4 fp16 share+sdpa+chunk4+fp16

Exact variants must print the same loss_first as base (fp16 will differ). Patches the model only in
this process; nothing in the repo changes.
"""
import json
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '.')
import config as C  # noqa: E402
import semantic_marl.model as M  # noqa: E402
from semantic_marl.agent import NODE_INPUT_DIM  # noqa: E402
from semantic_marl.buffer import ReplayBuffer, collate_observations  # noqa: E402
from semantic_marl.model import PolicyNet, QNet  # noqa: E402
from train import Runner, episode_kwargs, map_list, parse_args  # noqa: E402

_orig_mha = M.MultiHeadAttention.forward
_orig_enc = M.Encoder.forward

def sdpa_mha(self, q, k=None, v=None, key_padding_mask=None, attn_mask=None):
    """Same maths as MultiHeadAttention.forward, fused attention. Mask -> additive float, built once per net."""
    if k is None: k = q
    if v is None: v = q
    b, nk, d = k.shape; nq = q.shape[1]
    Q = torch.matmul(q.reshape(-1, d), self.w_query).view(self.n_heads, b, nq, -1)
    K = torch.matmul(k.reshape(-1, d), self.w_key).view(self.n_heads, b, nk, -1)
    V = torch.matmul(v.reshape(-1, d), self.w_value).view(self.n_heads, b, nk, -1)
    if attn_mask is not None and attn_mask.dtype.is_floating_point:
        mask = attn_mask.to(Q.dtype)                       # prebuilt (b,1,n,n)
    else:
        m = None
        if attn_mask is not None: m = attn_mask.reshape(b, 1, nq, nk) > 0
        if key_padding_mask is not None:
            kp = key_padding_mask.reshape(b, 1, 1, nk) > 0
            m = kp if m is None else (m | kp)
        neg = -1e4 if Q.dtype == torch.float16 else -1e8
        mask = None if m is None else m.to(Q.dtype) * neg
    h = F.scaled_dot_product_attention(Q.transpose(0, 1), K.transpose(0, 1), V.transpose(0, 1), attn_mask=mask)
    out = torch.mm(h.permute(0, 2, 1, 3).reshape(-1, self.n_heads * h.shape[-1]),
                   self.w_out.view(-1, self.embedding_dim)).view(-1, nq, self.embedding_dim)
    return out, None

def sdpa_enc(self, src, key_padding_mask=None, attn_mask=None):
    b, n, _ = src.shape
    m = (attn_mask.reshape(b, n, n) > 0) | (key_padding_mask.reshape(b, 1, n) > 0)
    neg = -1e4 if src.dtype == torch.float16 else -1e8
    fm = (m.unsqueeze(1).to(src.dtype) * neg)
    for layer in self.layers:
        src = layer(src, key_padding_mask=None, attn_mask=fm)
    return src

_orig_ptr = M.SingleHeadAttention.forward
def ptr_fwd(self, q, k, mask=None):
    b, nk, d = k.shape; nq = q.size(1)
    Q = torch.matmul(q.reshape(-1, d), self.w_query).view(b, nq, -1)
    K = torch.matmul(k.reshape(-1, d), self.w_key).view(b, nk, -1)
    U = self.tanh_clipping * torch.tanh(self.norm_factor * torch.matmul(Q, K.transpose(1, 2))).float()
    if mask is not None: U = U.masked_fill(mask == 1, -1e8)   # fp32 here: safe
    return torch.log_softmax(U, dim=-1)

def patch(on):
    M.SingleHeadAttention.forward = ptr_fwd if on else _orig_ptr
    M.MultiHeadAttention.forward = sdpa_mha if on else _orig_mha
    M.Encoder.forward = sdpa_enc if on else _orig_enc

def chunked_batch(buf, bs, dev, nchunks):
    """Same samples as sample(); critic observations sorted by size and padded per chunk."""
    random.seed(123); b = random.sample(buf.data, bs)
    obs = collate_observations([t['obs'] for t in b], dev, compressed=True)
    next_obs = collate_observations([t['next_obs'] for t in b], dev, compressed=True)
    def chunks(key, hk, hs):
        n = np.array([t[key]['n'] for t in b]); perm = np.argsort(n, kind='stable')
        parts = np.array_split(perm, nchunks); out = []
        for p in parts:
            out.append(collate_observations([b[i][key] for i in p], dev, compressed=True,
                                            best_headings_from=[b[i][hk] for i in p]) +
                       [torch.tensor(np.array([b[i][s] for i in p]), dtype=torch.long, device=dev).unsqueeze(-1) for s in hs])
        inv = torch.tensor(np.argsort(perm), device=dev)
        return out, inv
    st, inv_s = chunks('gt', 'obs', ('agent_idx', 'agent_next_idx'))
    nst, inv_n = chunks('next_gt', 'next_obs', ('next_agent_idx', 'next_agent_next_idx'))
    f = lambda k, dt: torch.tensor([t[k] for t in b], dtype=dt, device=dev).view(-1, 1, 1)
    return obs, next_obs, (st, inv_s), (nst, inv_n), f('action', torch.long), f('reward', torch.float32), f('done', torch.float32)

def qcall(q, s):
    """s: plain arg list, or (chunk list, inverse permutation)."""
    if isinstance(s, tuple):
        out = torch.cat([q(*c) for c in s[0]], 0)
        return out[s[1]]
    return q(*s)

def update(batch, policy, q1, q2, q1t, q2t, opts, log_alpha, ent, share=False, amp=None, dev=None):
    policy_opt, q1_opt, q2_opt, alpha_opt = opts
    obs, next_obs, state, next_state, action, reward, done = batch
    ac = (lambda: torch.autocast(device_type=dev.type, dtype=amp)) if amp else (lambda: torch.autocast(device_type=dev.type, enabled=False))
    mse = nn.MSELoss()
    with ac():
        if share:  # one grad forward serves policy loss and q loss (same params, nothing updated in between)
            o1, o2 = qcall(q1, state), qcall(q2, state)
            qv = torch.min(o1, o2).detach().float()
        else:
            with torch.no_grad(): qv = torch.min(qcall(q1, state), qcall(q2, state)).float()
        logp = policy(*obs).float()
    alpha = log_alpha.exp().detach()
    pl = torch.sum(logp.exp().unsqueeze(2) * (alpha * logp.unsqueeze(2) - qv), dim=1).mean()
    policy_opt.zero_grad(); pl.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 100); policy_opt.step()
    with torch.no_grad(), ac():
        nl = policy(*next_obs).float()
        nq = torch.min(qcall(q1t, next_state), qcall(q2t, next_state)).float()
        vn = torch.sum(nl.unsqueeze(2).exp() * (nq - log_alpha.exp() * nl.unsqueeze(2)), dim=1).unsqueeze(1)
        tq = reward + C.GAMMA * (1 - done) * vn
    ql = []
    for q, o, opt in ((q1, o1 if share else None, q1_opt), (q2, o2 if share else None, q2_opt)):
        with ac():
            if o is None: o = qcall(q, state)
            l = mse(torch.gather(o.float(), 1, action), tq)
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(q.parameters(), 20000); opt.step(); ql.append(l.item())
    return [pl.item(), ql[0], ql[1]]


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def sample(buf, bs, dev):
    random.seed(123)
    return buf.sample(bs, dev, True, True)


def setup(dev):
    torch.manual_seed(0)
    policy = PolicyNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN).to(dev)
    qs = [QNet(NODE_INPUT_DIM, C.EMBEDDING_DIM, C.NUM_ANGLES_BIN, C.TRAIN_ALGO).to(dev) for _ in range(4)]
    qs[2].load_state_dict(qs[0].state_dict()); qs[3].load_state_dict(qs[1].state_dict())
    log_alpha = torch.tensor([-2.0], device=dev, requires_grad=True)
    opts = (torch.optim.Adam(policy.parameters(), 1e-5), torch.optim.Adam(qs[0].parameters(), 1e-5),
            torch.optim.Adam(qs[1].parameters(), 1e-5), torch.optim.Adam([log_alpha], 1e-4))
    ent = C.TARGET_ENTROPY_SCALE * (-np.log(1 / C.K_SIZE))
    return policy, qs, log_alpha, opts, ent


def parse_cfg(name):
    c = {}
    for part in name.split('+'):
        if part in ('sdpa', 'share'):
            c[part] = True
        elif part.startswith('chunk'):
            c['chunks'] = int(part[5:])
        elif part.startswith('bs'):
            c['bs'] = int(part[2:])
        elif part in ('fp16', 'bf16'):
            c['amp'] = torch.float16 if part == 'fp16' else torch.bfloat16
        elif part != 'base':
            raise SystemExit(f'unknown variant part: {part}')
    return c


def main():
    dev = torch.device(sys.argv[1]); torch.set_num_threads(int(sys.argv[2])); names = sys.argv[3:] or ['base', 'sdpa']
    sys.argv = ['train.py']
    runner = Runner(0, episode_kwargs(parse_args()), map_list(C.TRAIN_MAP_DIR), 'runs/bench_gifs', seed=0)
    buf, ep, t = ReplayBuffer(100000), 0, time.time()
    while len(buf) < 600:
        buf.extend(runner.job(runner.net.state_dict(), ep)[0]); ep += 1
    print(f'collected {len(buf)} transitions in {ep} episodes, {time.time() - t:.0f}s', flush=True)
    for name in names:
        c = parse_cfg(name); patch(c.get('sdpa', False))
        policy, qs, log_alpha, opts, ent = setup(dev)
        bs = c.get('bs', C.BATCH_SIZE)
        if dev.type == 'cuda':
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ts, first = [], None
        try:
            for i in range(4):  # first call is warm-up
                batch = chunked_batch(buf, bs, dev, c['chunks']) if 'chunks' in c else sample(buf, bs, dev)
                sync(dev); t = time.time()
                r = update(batch, policy, *qs, opts, log_alpha, ent, share=c.get('share', False), amp=c.get('amp'), dev=dev)
                sync(dev); ts.append(time.time() - t)
                first = first or r
        except torch.cuda.OutOfMemoryError:
            print(json.dumps(dict(name=name, error='OOM')), flush=True); continue
        mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0
        print(json.dumps(dict(name=name, update_s=round(float(np.mean(ts[1:])), 3), peak_gb=round(mem, 2),
                              loss_first=[round(x, 5) for x in first])), flush=True)


if __name__ == '__main__':
    main()
