"""
Observation compression, batching and replay buffer.

MARVEL pads every observation to a fixed size and stores the next observation as a second copy,
which costs about 0.5 MB per transition. Here observations are stored unpadded and compressed
(packed adjacency bits, float16 distributions), the next observation is a reference to the next
step's object, and batches are padded on the fly to the largest graph in the batch.
"""
import random
from collections import deque

import numpy as np
import torch

from config import CRITIC_CHUNKS, K_SIZE, NUM_ANGLES_BIN, NUM_HEADING_CANDIDATES, W_EXPLORE, W_SEMANTIC_IND, W_SEMANTIC_TEAM
from semantic_marl.semantics import N_OBJECTS, NOVEL_CELL_CONSTANT

OBS_KEYS = ['node_inputs', 'node_padding_mask', 'edge_mask', 'current_index', 'current_edge', 'edge_padding_mask',
            'frontier_distribution', 'heading_visited', 'neighbor_best_headings']


def blend_reward(parts, prior_weight, explore_weight=W_EXPLORE):
    """Reward of an --e2e transition for a given weight of the hand-written prior (1 = prior only, 0 = constant).
    parts = [rest, individual prior sum, individual cell count, team prior sum, team cell count, explore], the novel-area
    terms already divided by the episode's sem_norm, `explore` the unweighted MARVEL terms (individual + team), weighted
    here by `explore_weight` so that train.py can anneal it with the prior. Transitions of 5 parts (older code) have the
    MARVEL terms inside `rest`. Works on a vector or an array (b, 5 or 6)."""
    parts = np.asarray(parts, dtype=np.float64)
    rest, ind_prior, ind_count, team_prior, team_count = (parts[..., i] for i in range(5))
    w, c = prior_weight, NOVEL_CELL_CONSTANT
    out = (rest + W_SEMANTIC_IND * (w * ind_prior + (1 - w) * c * ind_count)
           + W_SEMANTIC_TEAM * (w * team_prior + (1 - w) * c * team_count))
    if parts.shape[-1] > 5:
        out = out + explore_weight * parts[..., 5]
    return out


def compress_obs(obs, aux_labels=None):
    """aux_labels: optional (n, N_OBJECTS) bool, the objects in the ground-truth room of every node (auxiliary loss)."""
    n = obs['node_inputs'].shape[0]
    out = {
        'n': n,
        'node_inputs': obs['node_inputs'].astype(np.float32),
        'edge_mask': np.packbits(obs['edge_mask'].astype(bool), axis=1),
        'current_index': int(obs['current_index']),
        'current_edge': obs['current_edge'].astype(np.int16),
        'edge_padding_mask': obs['edge_padding_mask'].astype(bool),
        'frontier_distribution': obs['frontier_distribution'].astype(np.float16),
        'heading_visited': obs['heading_visited'].astype(bool),
    }
    if 'neighbor_best_headings' in obs:
        out['neighbor_best_headings'] = obs['neighbor_best_headings'].astype(bool)
    if aux_labels is not None:
        out['aux_labels'] = np.packbits(aux_labels.astype(bool), axis=1)
    return out


def _decompress_edge(c):
    return np.unpackbits(c['edge_mask'], axis=1, count=c['n']).astype(bool)


def collate_observations(obs_list, device, compressed=False, best_headings_from=None):
    """Pad a list of observations into the tensors expected by PolicyNet / QNet.

    Returns [node_inputs, node_padding_mask, edge_mask, current_index, current_edge, edge_padding_mask,
             frontier_distribution, heading_visited, neighbor_best_headings].
    `best_headings_from`: list of observations providing neighbor_best_headings (the critic reuses the
    candidate headings of the policy observation).
    """
    b = len(obs_list)
    n_max = max(o['node_inputs'].shape[0] for o in obs_list)
    d = obs_list[0]['node_inputs'].shape[1]
    node_inputs = np.zeros((b, n_max, d), dtype=np.float32)
    node_pad = np.ones((b, 1, n_max), dtype=bool)
    edge_mask = np.ones((b, n_max, n_max), dtype=bool)
    current_index = np.zeros((b, 1, 1), dtype=np.int64)
    current_edge = np.zeros((b, K_SIZE, 1), dtype=np.int64)
    edge_pad = np.ones((b, 1, K_SIZE), dtype=bool)
    fdist = np.zeros((b, n_max, NUM_ANGLES_BIN), dtype=np.float32)
    hvis = np.zeros((b, n_max, NUM_ANGLES_BIN), dtype=np.float32)
    best = np.zeros((b, K_SIZE, NUM_HEADING_CANDIDATES, NUM_ANGLES_BIN), dtype=np.float32)
    head_src = best_headings_from if best_headings_from is not None else obs_list
    for i, o in enumerate(obs_list):
        n = o['node_inputs'].shape[0]
        k = len(o['current_edge'])
        node_inputs[i, :n] = o['node_inputs']
        node_pad[i, 0, :n] = False
        edge_mask[i, :n, :n] = _decompress_edge(o) if compressed else o['edge_mask'].astype(bool)
        current_index[i, 0, 0] = o['current_index']
        current_edge[i, :k, 0] = o['current_edge']
        edge_pad[i, 0, :k] = o['edge_padding_mask']
        fdist[i, :n] = o['frontier_distribution']
        hvis[i, :n] = o['heading_visited']
        h = head_src[i]['neighbor_best_headings']
        best[i, :h.shape[0]] = h
    t = lambda a: torch.from_numpy(a).to(device)
    return [t(node_inputs), t(node_pad), t(edge_mask), t(current_index), t(current_edge), t(edge_pad), t(fdist),
            t(hvis), t(best)]


class ReplayBuffer:
    """Transitions are dicts: obs, gt, action, reward, done, next_obs, next_gt, idx, next_idx, nn_idx, nn_next_idx."""

    def __init__(self, capacity):
        self.data = deque(maxlen=capacity)

    def __len__(self):
        return len(self.data)

    def extend(self, transitions):
        self.data.extend(transitions)

    def sample(self, batch_size, device, use_gt_critic, use_agent_decoder, chunks=CRITIC_CHUNKS, extras=False,
               prior_weight=None, explore_weight=W_EXPLORE):
        """Returns obs, next_obs, state, next_state, action, reward, done.

        `state` / `next_state` are `(chunks, inverse)`: critic inputs sorted by graph size and padded per
        chunk (graphs differ a lot in size, so one padded tensor wastes compute). Run a critic with
        train.run_critic, which concatenates the chunk outputs and restores the batch order.
        prior_weight: --e2e only, recompute every reward with this weight of the hand-written prior (blend_reward)
        instead of the one it was collected with, and this weight of the MARVEL terms (explore_weight).
        extras: append a dict with 'aux_labels' (b, n_max, N_OBJECTS) float, same padding as obs.
        """
        batch = random.sample(self.data, batch_size)
        obs = collate_observations([tr['obs'] for tr in batch], device, compressed=True)
        next_obs = collate_observations([tr['next_obs'] for tr in batch], device, compressed=True)
        if use_gt_critic:
            state = self._critic_chunks(batch, 'gt', 'obs', ('agent_idx', 'agent_next_idx'), chunks, device,
                                        use_agent_decoder)
            next_state = self._critic_chunks(batch, 'next_gt', 'next_obs', ('next_agent_idx', 'next_agent_next_idx'),
                                             chunks, device, use_agent_decoder)
        else:
            state = self._critic_chunks(batch, 'obs', None, ('agent_idx', 'agent_next_idx'), chunks, device,
                                        use_agent_decoder)
            next_state = self._critic_chunks(batch, 'next_obs', None, ('next_agent_idx', 'next_agent_next_idx'),
                                             chunks, device, use_agent_decoder)
        action = torch.tensor([tr['action'] for tr in batch], dtype=torch.long, device=device).view(-1, 1, 1)
        if prior_weight is None:
            rewards = [tr['reward'] for tr in batch]
        else:
            rewards = blend_reward(np.array([tr['reward_parts'] for tr in batch]), prior_weight, explore_weight)
        reward = torch.tensor(rewards, dtype=torch.float32, device=device).view(-1, 1, 1)
        done = torch.tensor([tr['done'] for tr in batch], dtype=torch.float32, device=device).view(-1, 1, 1)
        if not extras:
            return obs, next_obs, state, next_state, action, reward, done
        labels = np.zeros((batch_size, obs[0].shape[1], N_OBJECTS), dtype=np.float32)
        for i, tr in enumerate(batch):
            n = tr['obs']['n']
            labels[i, :n] = np.unpackbits(tr['obs']['aux_labels'], axis=1, count=N_OBJECTS)
        return obs, next_obs, state, next_state, action, reward, done, {'aux_labels': torch.from_numpy(labels).to(device)}

    @staticmethod
    def _critic_chunks(batch, key, headings_key, agent_keys, chunks, device, use_agent_decoder):
        """Split the batch into size-sorted chunks (stable sort, so ties keep batch order). One chunk keeps
        the batch order and is exactly the old unchunked tensor."""
        perm = np.arange(len(batch))
        if chunks > 1:
            perm = np.argsort([tr[key]['n'] for tr in batch], kind='stable')
        out = []
        for part in np.array_split(perm, min(chunks, len(batch))):
            sub = [batch[i] for i in part]
            args = collate_observations([tr[key] for tr in sub], device, compressed=True,
                                        best_headings_from=[tr[headings_key] for tr in sub] if headings_key else None)
            if use_agent_decoder:
                args += [torch.tensor(np.array([tr[k] for tr in sub]), dtype=torch.long, device=device).unsqueeze(-1)
                         for k in agent_keys]
            out.append(args)
        return out, torch.from_numpy(np.argsort(perm)).to(device)
