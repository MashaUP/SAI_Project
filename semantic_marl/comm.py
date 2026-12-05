"""
Inter-robot communication.

Every decision step has two communication rounds, both all-to-all broadcasts:

1. MAP round: each robot sends the cells it sensed since its previous message (a delta packet with
   occupancy + semantics), its pose and the targets it has reached. Receivers fuse the packet in
   their own local map and update their knowledge of the teammates.
2. INTENT round: after the policy has chosen an action, each robot sends the node it wants to
   reach. Every robot runs the same deterministic conflict-resolution rule on the intents it
   received, so two robots never pick the same node, without any central coordinator.

The channel is ideal by default (phase 1: ground truth, synchronized, no losses). Range limits,
message drops and delays are already implemented, so the noisy / unsynchronized experiments only
require changing COMM_* in config.py or the command-line flags.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from semantic_marl.belief import Packet


@dataclass
class Message:
    sender: int
    step: int
    kind: str  # 'map' or 'intent'
    location: np.ndarray
    heading: float
    packet: Optional[Packet] = None
    reached_targets: frozenset = field(default_factory=frozenset)
    intent: Optional[np.ndarray] = None  # next node (map round: None)
    intent_dist: float = 0.0
    goal: Optional[np.ndarray] = None  # long-term goal, only used by the heuristic baselines


class CommChannel:
    def __init__(self, n_agents, comm_range=None, drop_prob=0.0, delay=0, rng=None):
        self.n_agents = n_agents
        self.comm_range = comm_range
        self.drop_prob = drop_prob
        self.delay = delay
        self.rng = rng if rng is not None else np.random.default_rng()
        self.queues = defaultdict(list)  # receiver -> [(delivery_step, message)]
        self.stats = {'messages_sent': 0, 'messages_dropped': 0, 'cells_sent': 0}

    def broadcast(self, message, positions):
        """Send `message` to every other robot. `positions` (n, 2) are the true robot positions,
        used only to apply the range limit (the channel is part of the simulator)."""
        for receiver in range(self.n_agents):
            if receiver == message.sender:
                continue
            self.stats['messages_sent'] += 1
            if message.packet is not None:
                self.stats['cells_sent'] += len(message.packet)
            if self.comm_range is not None:
                d = np.linalg.norm(np.asarray(positions[receiver]) - np.asarray(positions[message.sender]))
                if d > self.comm_range:
                    self.stats['messages_dropped'] += 1
                    continue
            if self.drop_prob > 0 and self.rng.random() < self.drop_prob:
                self.stats['messages_dropped'] += 1
                continue
            # intents are only useful in the same step: they are never delayed
            delay = 0 if message.kind == 'intent' else self.delay
            self.queues[receiver].append((message.step + delay, message))

    def receive(self, receiver, step, kind):
        ready, keep = [], []
        for due, msg in self.queues[receiver]:
            if msg.kind == kind and due <= step:
                ready.append(msg)
            elif msg.kind == 'intent' and due < step:
                continue  # stale intents are discarded
            else:
                keep.append((due, msg))
        self.queues[receiver] = keep
        return sorted(ready, key=lambda m: (m.step, m.sender))


def resolve_conflicts(own_id, own_location, intents, find_alternative):
    """Deterministic decentralized de-confliction (same rule as MARVEL's central one).

    Robots are processed by increasing travel distance (ties: lower id first). A robot whose
    intended node is already taken moves to the closest free alternative node. Every robot runs
    this on the intents it received and keeps only its own result.

    Args:
        own_id: id of the robot running the rule.
        own_location: its current location (the intents of the others carry theirs).
        intents: dict sender -> (intended node coords, travel distance, sender location), including own intent.
        find_alternative: callable(coords, taken_keys, sender_location) -> alternative coords. It must
            return a node the sender can reach in one move (see `rollout.alternative_node`).
    Returns:
        final node coords for `own_id`.
    """
    order = sorted(intents.keys(), key=lambda a: (intents[a][1], a))
    taken = set()
    final = {}
    for a in order:
        coords = np.asarray(intents[a][0])
        key = (round(float(coords[0]), 1), round(float(coords[1]), 1))
        if key in taken:
            location = own_location if a == own_id else intents[a][2]
            coords = find_alternative(coords, taken, location)
            key = (round(float(coords[0]), 1), round(float(coords[1]), 1))
        taken.add(key)
        final[a] = coords
    return final[own_id]
