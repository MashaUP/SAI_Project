"""
Semantic layer for MARVEL maps.

MARVEL maps are pure occupancy grids. They are built from roughly 5 m blocks: rooms are blobs at
least two blocks wide, connected by one-block-wide passages. We exploit this structure:

1. Room segmentation: a morphological opening with a kernel wider than one block removes the
   passages; every remaining connected component is a room. The removed cells are grouped into
   connected components: a component that touches exactly one room is an alcove and is merged
   into it, everything else becomes a corridor.
2. Room types: every room gets a type (kitchen, bedroom, ...). Types are sampled with a size bias
   (living rooms and dining rooms prefer big rooms, bathrooms prefer small ones) and a minimum set
   of types is guaranteed so that every map is a plausible building.
3. Objects: for every room and every object category, an instance is placed with probability
   P(object | room type) (OBJECT_ROOM_PRIOR). Instances are small squares (0.8 to 1.2 m) placed
   close to the walls. Objects do not block motion: MARVEL robots are drones flying at 2 m.

The same co-occurrence table is exposed to the agents as a common-sense prior (it can be switched
off with USE_PRIOR_FEATURES, or replaced by an LLM-derived prior, see the README).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from config import OBJECT_SIZE_RANGE, ROOM_OPENING_SIZE

ROOM_TYPES = ['corridor', 'living_room', 'kitchen', 'bedroom', 'bathroom', 'office', 'dining_room']
OBJECTS = ['fridge', 'oven', 'sink', 'sofa', 'tv', 'bed', 'wardrobe', 'toilet', 'shower', 'desk',
           'bookshelf', 'dining_table', 'plant']
N_ROOM_TYPES = len(ROOM_TYPES)
N_OBJECTS = len(OBJECTS)
ROOM_INDEX = {name: i for i, name in enumerate(ROOM_TYPES)}

# Categories that can be asked as navigation targets (all of them by default).
TARGET_CATEGORIES = list(range(N_OBJECTS))

_PRIOR_ROWS = {
    #               fridge oven  sink  sofa  tv    bed   wardr toilet shower desk  books dtable plant
    'corridor':    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.00, 0.00, 0.00, 0.10, 0.00, 0.20],
    'living_room': [0.00, 0.00, 0.00, 0.95, 0.85, 0.00, 0.00, 0.00, 0.00, 0.05, 0.40, 0.15, 0.50],
    'kitchen':     [0.95, 0.90, 0.90, 0.00, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.35, 0.15],
    'bedroom':     [0.00, 0.00, 0.00, 0.00, 0.20, 0.97, 0.85, 0.00, 0.00, 0.30, 0.15, 0.00, 0.10],
    'bathroom':    [0.00, 0.00, 0.90, 0.00, 0.00, 0.00, 0.00, 0.95, 0.80, 0.00, 0.00, 0.00, 0.05],
    'office':      [0.05, 0.00, 0.00, 0.10, 0.05, 0.00, 0.00, 0.00, 0.00, 0.95, 0.70, 0.00, 0.30],
    'dining_room': [0.00, 0.00, 0.00, 0.05, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00, 0.10, 0.95, 0.35],
}
# P(an instance of object o is in a room | room type r), shape (N_ROOM_TYPES, N_OBJECTS)
OBJECT_ROOM_PRIOR = np.array([_PRIOR_ROWS[r] for r in ROOM_TYPES], dtype=np.float32)

# Colors for plotting
ROOM_COLORS = np.array([
    [0.80, 0.80, 0.80],  # corridor
    [0.99, 0.80, 0.55],  # living_room
    [0.60, 0.85, 0.60],  # kitchen
    [0.65, 0.75, 0.95],  # bedroom
    [0.60, 0.90, 0.95],  # bathroom
    [0.90, 0.70, 0.90],  # office
    [0.95, 0.95, 0.60],  # dining_room
])
OBJECT_COLORS = np.array([
    [0.10, 0.45, 0.10], [0.45, 0.25, 0.05], [0.05, 0.35, 0.60], [0.80, 0.35, 0.00], [0.20, 0.20, 0.20],
    [0.10, 0.10, 0.65], [0.50, 0.15, 0.50], [0.00, 0.55, 0.55], [0.25, 0.55, 0.85], [0.55, 0.10, 0.10],
    [0.40, 0.30, 0.15], [0.65, 0.55, 0.00], [0.00, 0.70, 0.20],
])


@dataclass
class SemanticMap:
    room_id: np.ndarray  # (H, W) int32, -1 on walls
    room_type: np.ndarray  # (H, W) int8, -1 on walls
    object_map: np.ndarray  # (H, W) int16, 0 = no object, k + 1 = object category k
    instances: list = field(default_factory=list)  # dicts: category, room, cells (ys, xs), center (x, y)


def segment_rooms(free, opening_size=ROOM_OPENING_SIZE):
    """Split free space into rooms and corridors. Returns (room_id map, is_corridor list)."""
    structure = np.ones((opening_size, opening_size), dtype=bool)
    rooms_mask = ndi.binary_opening(free, structure=structure) & free
    room_lab, n_rooms = ndi.label(rooms_mask)

    rest = free & ~rooms_mask
    rest_lab, n_rest = ndi.label(rest, structure=np.ones((3, 3)))
    room_id = np.where(room_lab > 0, room_lab - 1, -1).astype(np.int32)
    is_corridor = [False] * n_rooms

    next_id = n_rooms
    dilate = np.ones((3, 3), dtype=bool)
    for k in range(1, n_rest + 1):
        comp = rest_lab == k
        ring = ndi.binary_dilation(comp, structure=dilate) & ~comp
        touching = np.unique(room_lab[ring])
        touching = touching[touching > 0]
        if len(touching) == 1:
            room_id[comp] = touching[0] - 1  # alcove: merge into its only room
        else:
            room_id[comp] = next_id
            is_corridor.append(True)
            next_id += 1
    return room_id, is_corridor


def assign_room_types(room_id, is_corridor, rng):
    n = len(is_corridor)
    types = np.zeros(n, dtype=np.int8)  # corridor by default
    room_ids = [i for i in range(n) if not is_corridor[i]]
    if not room_ids:
        return types
    areas = np.array([np.sum(room_id == i) for i in room_ids], dtype=float)
    n_rooms = len(room_ids)

    plan = (['kitchen'] * (1 if n_rooms < 14 else 2)
            + ['living_room'] * (1 + int(n_rooms >= 12))
            + ['dining_room'] * (1 + int(n_rooms >= 20))
            + ['bathroom'] * max(1, int(round(0.15 * n_rooms))))
    plan = plan[:n_rooms]
    free_slots = list(range(n_rooms))

    def pick(weights):
        w = np.array([weights[i] for i in free_slots])
        j = rng.choice(len(free_slots), p=w / w.sum())
        return free_slots.pop(j)

    big = areas ** 2
    small = 1.0 / areas ** 2
    flat = np.ones_like(areas)
    # place the size-constrained types first
    for name in sorted(plan, key=lambda s: {'living_room': 0, 'dining_room': 1, 'bathroom': 2}.get(s, 3)):
        weights = big if name in ('living_room', 'dining_room') else small if name == 'bathroom' else flat
        slot = pick(weights)
        types[room_ids[slot]] = ROOM_INDEX[name]
    for slot in free_slots:
        types[room_ids[slot]] = ROOM_INDEX['bedroom'] if rng.random() < 0.6 else ROOM_INDEX['office']
    return types


def _candidate_cells(room_mask, blocked, size):
    """Cells where a size x size object fits inside the room, close to a wall, not overlapping."""
    inside = ndi.binary_erosion(room_mask, structure=np.ones((size + 2, size + 2)), border_value=0)
    dist = ndi.distance_transform_edt(room_mask)
    near_wall = dist <= size + 3
    ok = inside & near_wall & ~blocked
    if not ok.any():
        ok = inside & ~blocked
    return np.argwhere(ok)


def place_objects(room_id, room_types, rng):
    h, w = room_id.shape
    object_map = np.zeros((h, w), dtype=np.int16)
    blocked = np.zeros((h, w), dtype=bool)
    instances = []
    for rid, rtype in enumerate(room_types):
        room_mask = room_id == rid
        probs = OBJECT_ROOM_PRIOR[rtype]
        for obj in range(N_OBJECTS):
            if rng.random() >= probs[obj]:
                continue
            size = int(rng.integers(OBJECT_SIZE_RANGE[0], OBJECT_SIZE_RANGE[1] + 1))
            cand = _candidate_cells(room_mask, blocked, size)
            if len(cand) == 0:
                continue
            cy, cx = cand[rng.integers(len(cand))]
            y0, x0 = cy - size // 2, cx - size // 2
            ys, xs = np.mgrid[y0:y0 + size, x0:x0 + size]
            ys, xs = ys.ravel(), xs.ravel()
            valid = room_mask[ys, xs]
            ys, xs = ys[valid], xs[valid]
            if ys.size == 0:
                continue
            object_map[ys, xs] = obj + 1
            y_lo, y_hi = max(y0 - 3, 0), min(y0 + size + 3, h)
            x_lo, x_hi = max(x0 - 3, 0), min(x0 + size + 3, w)
            blocked[y_lo:y_hi, x_lo:x_hi] = True
            instances.append({'category': obj, 'room': rid, 'cells': (ys, xs),
                              'center': (float(xs.mean()), float(ys.mean()))})
    return object_map, instances


def generate_semantics(free, rng):
    """Build the full semantic layer for a free-space mask (H, W) bool."""
    room_id, is_corridor = segment_rooms(free)
    room_types = assign_room_types(room_id, is_corridor, rng)
    room_type_map = np.full(room_id.shape, -1, dtype=np.int8)
    valid = room_id >= 0
    room_type_map[valid] = room_types[room_id[valid]]
    object_map, instances = place_objects(room_id, room_types, rng)
    return SemanticMap(room_id=room_id, room_type=room_type_map, object_map=object_map, instances=instances)


def relevance_of_room_types(room_types, targets):
    """max over remaining targets of P(target | room type); room type -1 (unknown) -> 0."""
    room_types = np.asarray(room_types)
    out = np.zeros(room_types.shape, dtype=np.float32)
    if len(targets) == 0:
        return out
    table = OBJECT_ROOM_PRIOR[:, list(targets)].max(axis=1)  # (N_ROOM_TYPES,)
    known = room_types >= 0
    out[known] = table[room_types[known]]
    return out


def relevance_with_unknown(room_types, targets):
    """relevance_of_room_types, but a corridor or unknown cell is worth what an unseen room is expected to hold
    (mean over the non-corridor room types): a frontier into the unknown beats one inside a room of the wrong
    type, instead of being worth 0 like it."""
    room_types = np.asarray(room_types)
    out = relevance_of_room_types(room_types, targets)
    if len(targets) == 0:
        return out
    table = OBJECT_ROOM_PRIOR[:, list(targets)].max(axis=1)
    unknown = (room_types < 0) | (room_types == ROOM_INDEX['corridor'])
    out[unknown] = np.delete(table, ROOM_INDEX['corridor']).mean()
    return out


def mean_relevance(targets):
    """Average over room types of relevance_of_room_types: a room-blind weight for novel area."""
    if len(targets) == 0:
        return 0.0
    return float(OBJECT_ROOM_PRIOR[:, list(targets)].max(axis=1).mean())


# room-blind weight of a novel cell once the annealed prior is gone: mean over all single targets, so the reward keeps its size
NOVEL_CELL_CONSTANT = float(np.mean([mean_relevance([t]) for t in range(N_OBJECTS)]))
