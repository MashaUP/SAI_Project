"""
Global configuration for Semantic Cooperative Object Navigation (built on MARVEL).

Geometric constants (cell size, node resolution, ...) are kept identical to MARVEL so that
their maps, graph construction and network architecture can be reused without changes.
Everything that is new in this project (semantics, task, communication, rewards) is grouped
in its own section below.

Values that you may want to change from the command line (number of agents, FoV, sensor range,
communication model, ...) are also accepted as arguments by `train.py` and `evaluate.py`.
"""
import os


def _env_flag(name, default):
    """Ablation switch read from the environment when set. `train.py --no-prior / --no-room` and
    `evaluate.py` (from the checkpoint) set these variables before anything imports this module, so
    every process, Ray and multiprocessing workers included, sees the same value."""
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in ('1', 'true', 'yes')


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
RUN_NAME = 'sem_marl'
TRAIN_MAP_DIR = 'maps/train'
TEST_MAP_DIR = 'maps/test'
MODEL_DIR = f'runs/{RUN_NAME}/model'
GIF_DIR = f'runs/{RUN_NAME}/gifs'

# --------------------------------------------------------------------------------------
# Map representation (same as MARVEL)
# --------------------------------------------------------------------------------------
FREE = 255
OCCUPIED = 1
UNKNOWN = 127

CELL_SIZE = 0.4  # meters per cell
NODE_RESOLUTION = 4.0  # meters between graph nodes
FRONTIER_CELL_SIZE = 2 * CELL_SIZE

# --------------------------------------------------------------------------------------
# Team, motion and sensor (same defaults as MARVEL)
# --------------------------------------------------------------------------------------
N_AGENTS = 4
FOV = 120  # degrees
SENSOR_RANGE = 10  # meters
UTILITY_RANGE_FACTOR = 0.9  # utility range = factor * sensor range
MIN_UTILITY = 1
VELOCITY = 1.0  # m/s
YAW_RATE = 35  # deg/s
NUM_SIM_STEPS = 6  # sensing sub-steps while moving between two graph nodes
NUM_ANGLES_BIN = 36
NUM_HEADING_CANDIDATES = 3
SENSOR_ANGLE_INC = 0.5  # degrees between two rays of the raycaster


def updating_map_size(sensor_range):
    """Side (m) of the local window used to update the graph around a robot."""
    return 4 * sensor_range + 4 * NODE_RESOLUTION


# --------------------------------------------------------------------------------------
# Graph / network sizes (same as MARVEL)
# --------------------------------------------------------------------------------------
NUM_NODE_NEIGHBORS = 5  # 5x5 neighbourhood on the node lattice
K_SIZE = NUM_NODE_NEIGHBORS ** 2
EMBEDDING_DIM = 128

# --------------------------------------------------------------------------------------
# Semantic task (NEW)
# --------------------------------------------------------------------------------------
TARGETS_PER_EPISODE = 1  # how many object categories the team has to find
SUCCESS_MODE = 'reach'  # 'reach': a robot must stand on a node close to the target, 'see': observing it is enough
SUCCESS_DISTANCE = 4.0  # meters, a node is a goal node if it is this close to a target cell with line of sight
MAX_EPISODE_STEP = 128
ROOM_OPENING_SIZE = 20  # cells, kernel of the morphological opening used to split rooms from corridors
OBJECT_SIZE_RANGE = (2, 3)  # object footprint side in cells (0.8 m to 1.2 m)

# Observation ablation switches (keep the network input size constant, they only zero features)
# Set them with `train.py --no-prior / --no-room` (E2a / E2b), not by editing this file.
USE_ROOM_FEATURES = _env_flag('SEMMARL_USE_ROOM', True)  # one-hot room type of every node
USE_PRIOR_FEATURES = _env_flag('SEMMARL_USE_PRIOR', True)  # room/target co-occurrence prior (relevance and semantic utility)

# End-to-end semantics (docs/end_to_end_semantics_plan.md). `train.py --e2e` replaces the hand-written prior features
# (columns sem_utility, relevance: zero) with raw observations the network learns from: frontier cells per room type
# and the object categories seen near the node. Off: observation, reward and checkpoints are exactly the old ones.
USE_E2E_FEATURES = _env_flag('SEMMARL_E2E', False)
OBJ_FEATURE_RADIUS = 4.0  # meters, "objects seen near a node" (one node spacing)

# --------------------------------------------------------------------------------------
# Communication model (NEW). Defaults = ideal channel, as asked for the first phase.
# --------------------------------------------------------------------------------------
COMM_RANGE = None  # meters, None = unlimited
COMM_DROP_PROB = 0.0  # probability that a single message is lost
COMM_DELAY = 0  # delivery delay in decision steps

# Semantic noise (phase 2, E6). Defaults = noise-free.
ROOM_NOISE_PROB = 0.0  # probability a sensed free cell gets a wrong room label
OBJ_FN_PROB = 0.0      # probability a sensed object cell is missed (labeled 0)
OBJ_FP_PROB = 0.0      # probability an empty free cell gets a spurious object label
SEMANTIC_FUSION = True # fuse noisy packets via per-class majority counts (False = overwrite)
# Test-time check that the policy uses semantics: every non-corridor room type is replaced by another
# one (a random derangement per episode), so objects are no longer where the prior expects them.
# Buildings, objects, targets and start poses are unchanged, so episodes stay paired with normal ones.
ROOM_LABEL_SHUFFLE = False

# --------------------------------------------------------------------------------------
# Reward (NEW). The MARVEL exploration terms are kept but down-weighted.
# --------------------------------------------------------------------------------------
R_STEP = -0.5  # team, every decision step (pushes for short episodes)
W_EXPLORE = 0.5  # weight of MARVEL's frontier / heading rewards
W_SEMANTIC_IND = 1.0  # individual, relevance-weighted novel area seen by this robot
W_SEMANTIC_TEAM = 0.5  # team, relevance-weighted novel area seen by the whole team
R_TARGET_SEEN = 5.0  # team, first time a remaining target enters the team knowledge
R_TARGET_REACHED = 20.0  # team, a target is reached (episode ends when all are reached)
W_PROGRESS = 0.5  # individual, graph distance reduction towards a known target (per node spacing, 4 m)
# --e2e only: the novel-area weight is w * relevance_with_unknown(room) + (1 - w) * NOVEL_CELL_CONSTANT, with w falling
# linearly from 1 to 0 over the first PRIOR_REWARD_ANNEAL episodes (train.py --prior-anneal): the prior is a teacher, not the goal
PRIOR_REWARD_ANNEAL = 4000
# --e2e reward fixes (defaults = the reward of run e2e5_a2k). Without them a policy trained with the prior annealed to 0
# learned to walk away from a target it had already seen: the dense exploration reward (about +0.4 to +1.9 per step)
# over the rest of the house was worth more than ending the episode with R_TARGET_REACHED (map 76 of the test set).
W_EXPLORE_FINAL = W_EXPLORE  # train.py --explore-final: W_EXPLORE falls to this value together with the prior weight
W_TARGET_ROOM = 0.0  # train.py --room-weight: novel cells in a room that really holds an unseen target (ground truth)
EXPLORE_OFF_WHEN_KNOWN = False  # train.py --explore-off-when-known: no exploration, coverage or room reward once every
                                # remaining target has been seen, so that only reaching it pays
# --e2e potential-based shaping (train.py --potential-shaping). The dense novel-area, room and frontier rewards are replaced by
# F = gamma * Phi(s') - Phi(s), Phi = their running total in the episode and Phi(terminal) = 0 (Ng, Harada, Russell 1999), which
# cannot change the optimal policy: without it the exploration reward is a positive flow per step and delaying (or avoiding
# to see / reach the target) pays. The MARVEL individual term depends on the action, so it cannot be shaped and is kept with a
# small weight: it must stay below -R_STEP / max(explore_reward) = 0.5 / 2 = 0.25, so that no step has a positive
# non-potential reward without real progress (a target seen or reached, or distance to a known target shortened).
POTENTIAL_SHAPING = False
W_EXPLORE_IND_POTENTIAL = 0.2  # weight of the individual MARVEL term (explore_reward, up to about 2 per step) under shaping
W_FRONTIER_POTENTIAL = 0.5  # weight of the shaped team frontier term (replaces W_EXPLORE * team_frontier_reward)
# Auxiliary loss on the policy's node embeddings (train.py --aux-weight): predict the object categories in each node's
# ground-truth room, so the encoder learns room-object relations from every observed room (ground truth used in training only)
AUX_LOSS_WEIGHT = 0.0

# --------------------------------------------------------------------------------------
# Training (SAC with centralized privileged critic, as MARVEL)
# --------------------------------------------------------------------------------------
TRAIN_ALGO = 3  # 0: SAC, 1: SAC + attentive critic (MAAC), 2: privileged GT critic, 3: both (MARVEL default); train.py --train-algo
NUM_META_AGENT = 8  # parallel rollout workers (set to #cores - 2 on your machine)
USE_GPU_GLOBAL = True  # learner on GPU
LR = 1e-5
ALPHA_LR = 1e-4
GAMMA = 0.99
BATCH_SIZE = 256
GPU_MEMORY_FRACTION = None  # e.g. 0.8 on 8 GB GPUs under Windows: train.py --gpu-mem-fraction (see train.py)
CRITIC_CHUNKS = 4  # critic graphs (200-400 nodes) are sorted by size and padded per chunk: less padding, same maths
REPLAY_SIZE = 10000
MINIMUM_BUFFER_SIZE = 2000
UPDATES_PER_EPISODE = 4
TARGET_UPDATE_INTERVAL = 64
TARGET_ENTROPY_SCALE = 0.05
SUMMARY_WINDOW = 32
SAVE_INTERVAL = 32  # episodes
SAVE_GIF_INTERVAL = 1000  # episodes
LOAD_MODEL = False
USE_WANDB = False
