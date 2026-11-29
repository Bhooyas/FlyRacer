import math

# Track
TRACK_STYLE = "circuit"                   # "circuit" (straights, hairpins, chicanes) or "blob" (old smooth loops)
TRACK_POINTS = 900                        # samples along the centerline
TRACK_WIDTH = 70.0                        # px, full width of the road
TRACK_BASE_RADIUS = 380.0                 # px, rough size of the loop
TRACK_HARMONICS = (2, 6)                  # shape = sum of cosine harmonics k=2..6 around a circle
TRACK_SHAPE_AMPLITUDE = (0.35, 0.8)       # bigger = more wiggly / less circular
TRACK_MIN_CURVE_RADIUS = 1.3              # x half-width; tighter corners are rejected
TRACK_MIN_SEPARATION = 1.6                # x width; distinct parts of the track must stay this far apart
TRACK_MAX_TRIES = 300

# Circuit style
TRACK_GRID_W = (5, 6)                     # grid columns (min, max)
TRACK_GRID_H = (3, 5)                     # grid rows (min, max)
TRACK_CELLS = (9, 15)                     # how many grid cells the outline encloses (min, max)
TRACK_CELL_SIZE = (150.0, 215.0)          # px, width of each column / height of each row
TRACK_SNAKE_P = 0.75                      # higher = longer winding corridors, lower = blobbier
TRACK_CORNERS = (10, 30)                  # accepted number of corners in the outline
TRACK_JITTER = 10.0 					  # px, random wobble of every corner
TRACK_CHAMFER_P = 0.3                     # chance a 90 degree corner becomes two 45-degree ones (diagonals)
TRACK_CORNER_RADIUS = 110.0               # px, cap on how widely a corner is rounded

# Car
DT = 1.0 / 30.0                           # seconds per env step
MAX_SPEED = 250.0                         # px/s
START_SPEED = 20.0                        # ps/s
ACCEL = 150.0                             # px/s^2 at full throttle
BRAKE = 320.0                             # px/s^2 at full brake
DRAG = 0.3                                # 1/s, linear drag
MAX_TURN_RATE = 3.0                       # rad/s at full steering
STEER_SPEED_REF = 40.0                    # px/s, below this the car tuns less (no spinning in place)
CAR_LENGTH = 24.0                         # px (drawing only)
CAR_WIDTH = 12.0                          # px (drawing only)

# Sensors
RAY_ANGLES_DEG = (-60, -30, 0, 30, 60)    # relative to heading, negative = left
RAY_RANGE = 300.0                         # px, max sensing distance
INCLUDE_SPEED_OBS = True                  # append normalized speed to observation

# Episode / Reward
MAX_STEPS = 3000
TRAIN_MAX_STEPS = 1000                    # training steps are cut off earlier ( a fast lap is ~400 steps)
STALL_STEPS = 150                         # truncate if no progress for ths many steps 
STALL_MIN_PROGRESS = 1.0                  # px of progress per step that count as "moving"
REWARD_LAP = 100.0                        # reward for finishing one full lap (spread over progress)
REWARD_CRASH = -2.0                       # small: progress should dominate, or sitting still beats driving
REWARD_TIME = -0.0                        # no per-step cost (it made crashing ealy look better than stalling)

# Connectome
DATA_DIR = "data"
NEURONS_CSV = "data/neurons.csv"
CONNECTIONS_CSV = "data/connections_princeton.csv"
CONNECTOME_CACHE = "data/connectome_cache.npz"
MIN_SYN = 5                               # drop neurons pairs with fewer synapses than this
IN_PER_CHANNEL = 25                       # descending neurons driven by each sensor channel
OUT_PER_GROUP = 30                        # motor neurons read by each output group
INTERFACE_SEED = 0                        # fixes which neurons are picked as inputs/outputs

# Fly brain (rate model)
BRAIN_SUBSTEPS = 5                        # network updates per env step
BRAIN_ALPHA = 0.5                         # leak: how fast activity follows its drive (1 = instant)
BRAIN_G_MAX = 24.0                        # recurrent scale g = G_MAX * sigmoid(s), s is learned
BRAIN_INPUT_SCALE = 5.0                   # multiplies input gains (makes sigma~0.5 steps sensible)
BRAIN_READOUT_SCALE = 5.0                 # multiplies readout weights (motor activity is small)
BRAIN_SETTLE_STEPS = 40                   # env-step used to settle the network on the nominal observation

# Seeds (train / test split)
TRAIN_SEEDS = range(0, 1000)
VAL_SEEDS = range(50_000,  50_010)        # used only to pich the best checkpoint
TEST_SEEDS = range(1_00_000, 1_00_020)    # never used for training

# Training (CMA-ES)
ES_POPSIZE = 24                           # candidates per generation
ES_SIGMA0 = 0.5                           # initial search step size
ES_GENERATIONS = 50
TRACKS_PER_GEN = 6                        # fresh random training tracks every generation
EVAL_EVERY = 5                            # generations between validation runs

# Rendering
WINDOW_SIZE = (800, 800)
FPS = 30
COLOR_BG = (34, 38, 44)
COLOR_ROAD = (70, 74, 82)
COLOR_EDGE = (235, 235, 235)
COLOR_START = (240, 200, 60)
COLOR_CAR = (255, 140, 40)
COLOR_RAY = (90, 200, 230)
COLOR_TEXT = (230, 230, 230)

RAY_ANGLES_RAD = tuple(math.radians(a) for a in RAY_ANGLES_DEG)
N_RAYS = len(RAY_ANGLES_DEG)
OBS_DIM = N_RAYS + (1 if INCLUDE_SPEED_OBS else 0)
