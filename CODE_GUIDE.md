# FlyRacer: code guide

A function-level tour of every file. Read the overview first; the per-file sections can then be used as a reference.

---

## 1. Overview

**The idea.** A car drives around randomly generated 2D tracks. Its "brain" is a *fixed* fruit-fly connectome (the adult ventral nerve cord, 23,665 neurons). Only a small set of gains on top of the wiring is trained, with CMA-ES. The test is **one shot**: the trained fly gets a single attempt on tracks it has never seen.

**The loop, in one picture**

```
 track seed ──► track.py ──► Track (centerline, road edges)
                                │
          ┌─────────────────────┴──────────────────────┐
          ▼                                            ▼
   env.py  (one car, Gymnasium)             batch_env.py (all cars as tensors)
   used for: keyboard, watching,            used for: training
   single-episode evaluation
          │  obs (5 rays + speed)                      │  obs (B, 6)
          ▼                                            ▼
   policy.act(obs)                            brain.act_t(obs)
   model.py: DummyPolicy / FlyPolicy          model.py: FlyBrain (batched rate model
                                                        on the connectome, on the GPU)
          │  action [steer, gas, brake]                │
          └──────────────► back to the car ◄───────────┘

 train.py:  es.py (CMA-ES) proposes parameters ─► utils.run_population scores them
            ─► es.tell() ─► repeat ─► save best checkpoint (picked on validation tracks)
 evaluate.py: load checkpoint ─► one attempt per unseen test track ─► table
 inference.py: pygame viewer (keyboard or trained policy)
```

**Three conventions to know**

| Convention | Meaning |
|---|---|
| **Observation** (6 numbers, all 0..1) | 5 ray distances at -60°, -30°, 0°, +30°, +60° (divided by `RAY_RANGE`), then speed / `MAX_SPEED`. Rays are ordered left to right. |
| **Action** (3 numbers) | `[steer, gas, brake]`. Steer is -1..1 (+1 = right on screen); gas and brake are 0..1. |
| **Coordinates** | Screen-like: x to the right, **y down**. A heading of 0 points right; a positive turn is clockwise on screen. |

**Data splits.** Training tracks are seeds `0..999`, validation `50000..50009` (only used to choose the best checkpoint), test `100000..100019` (never used for training or checkpoint choice). The same seed always produces the same track.

**Files at a glance**

| File | One-line purpose |
|---|---|
| `config.py` | Every tunable constant |
| `track.py` | Track generation and geometry queries (position on track, ray casting) |
| `env.py` | Gymnasium environment for one car |
| `batch_env.py` | The same race for many cars at once, as tensors |
| `render.py` | pygame drawing |
| `connectome.py` | Loads the connectome into a signed sparse matrix; picks input/output neurons |
| `model.py` | Policies: dummy MLP and the connectome fly brain (batched) |
| `es.py` | CMA-ES optimizer |
| `utils.py` | Seeds, episode runners, checkpoint save/load |
| `train.py` | Training script |
| `evaluate.py` | One-shot evaluation script |
| `inference.py` | Watch or drive in pygame |
| `README.md`, `.gitignore`, `requirements.txt` | Project housekeeping |
| `dummy_params.npz` | A trained dummy-MLP checkpoint (fly checkpoints are written as `fly_params.npz`) |

---

## 2. `config.py`: all constants

No functions. It is a flat list of constants, imported by every other file. The groups:

| Group | Constants | What they control |
|---|---|---|
| **Track** | `TRACK_STYLE`, `TRACK_POINTS`, `TRACK_WIDTH`, `TRACK_MIN_CURVE_RADIUS`, `TRACK_MIN_SEPARATION`, `TRACK_MAX_TRIES` | Which generator is used, how finely the centerline is sampled (900 points), road width (70 px), and the rejection rules (corners no tighter than 1.3 x half-width; separate parts of the road at least 1.6 x width apart). |
| **Circuit generator** | `TRACK_GRID_W/H`, `TRACK_CELLS`, `TRACK_CELL_SIZE`, `TRACK_SNAKE_P`, `TRACK_CORNERS`, `TRACK_JITTER`, `TRACK_CHAMFER_P`, `TRACK_CORNER_RADIUS` | Grid size, how many cells the outline encloses, cell sizes in px, how winding the shape is, accepted corner count, corner wobble, diagonal-corner probability, and corner rounding cap. |
| **Blob generator** | `TRACK_BASE_RADIUS`, `TRACK_HARMONICS`, `TRACK_SHAPE_AMPLITUDE` | Size and wobbliness of the older smooth loops. |
| **Car** | `DT`, `MAX_SPEED`, `START_SPEED`, `ACCEL`, `BRAKE`, `DRAG`, `MAX_TURN_RATE`, `STEER_SPEED_REF`, `CAR_LENGTH/WIDTH` | Physics step (1/30 s), speeds, throttle/brake strength, drag, steering rate, and drawing size. |
| **Sensors** | `RAY_ANGLES_DEG`, `RAY_RANGE`, `INCLUDE_SPEED_OBS` | Ray directions, sensing distance (300 px), whether speed is part of the observation. |
| **Episode / reward** | `MAX_STEPS`, `TRAIN_MAX_STEPS`, `STALL_STEPS`, `STALL_MIN_PROGRESS`, `REWARD_LAP`, `REWARD_CRASH`, `REWARD_TIME` | Episode length caps (evaluation vs training), stall cut-off, and the reward shape. |
| **Connectome** | `NEURONS_CSV`, `CONNECTIONS_CSV`, `CONNECTOME_CACHE`, `MIN_SYN`, `IN_PER_CHANNEL`, `OUT_PER_GROUP`, `INTERFACE_SEED` | Data file locations, minimum synapse count kept, how many descending neurons each sensor drives, how many motor neurons each output reads, and the seed fixing which neurons are chosen. |
| **Fly brain** | `BRAIN_SUBSTEPS`, `BRAIN_ALPHA`, `BRAIN_G_MAX`, `BRAIN_INPUT_SCALE`, `BRAIN_READOUT_SCALE`, `BRAIN_SETTLE_STEPS` | Network updates per car step, leak rate, maximum recurrent scale, parameter scalings, and settling time. |
| **Seeds** | `TRAIN_SEEDS`, `VAL_SEEDS`, `TEST_SEEDS` | The train / validation / test split. |
| **CMA-ES** | `ES_POPSIZE`, `ES_SIGMA0`, `ES_GENERATIONS`, `TRACKS_PER_GEN`, `EVAL_EVERY` | Population size, initial step size, number of generations, tracks per generation, validation interval. |
| **Rendering** | `WINDOW_SIZE`, `FPS`, `COLOR_*` | pygame window and colors. |
| **Derived** | `RAY_ANGLES_RAD`, `N_RAYS`, `OBS_DIM` | Computed from the above; do not edit. |

**Reward, concretely.** Each step the reward is `REWARD_LAP * delta / track_length` (so one full lap is worth 100), plus `REWARD_TIME` (0), plus `REWARD_CRASH` (-2) on the crashing step. Progress is the only thing that pays, which is why sitting still no longer beats driving.

> `TRAIN_MAX_STEPS` is 900 in the shipped config; if you raised it locally, your value wins.

---

## 3. `track.py`: tracks and geometry

### `class Track`
A finished track. Built from a closed centerline; everything else is derived.

**`__init__(center, width, seed)`** computes:
- `center` (N, 2): the centerline, no repeated end point. `n` is N.
- `seg_vec`, `seg_len`: vector and length of each segment (point i to i+1). `length` is the lap length. `cum` is the arc length at each point.
- `tangent`: unit direction at each point; the left/right unit normal comes from it.
- `left`, `right`: road edges, offset by `half_width` either side of the centerline.
- `_edge_a`, `_edge_s`: both edges as start points and vectors, stacked (left edge segments first, then right). Used for ray casting.
- `_win_loc`, `_win_ray`: **search windows** in segments (about 120 px for position, about 1.6 x ray range for rays, set from the segment spacing). They let queries look only near the car instead of at the whole track. They are `None` when the window would cover the whole track anyway.
- `start_pos`, `start_heading`: the car starts at `center[0]`, pointing along the tangent.

**`locate(p, hint=None)`**: finds where a point sits relative to the centerline. Projects `p` onto the nearest segment and returns `(arc_length_position, distance_to_centerline, segment_index)`. With a `hint` (the previous call's segment index) only nearby segments are checked, which is much faster. The distance is what decides a crash (`> half_width`); the arc length is what progress is built from.

**`is_on_track(p)`**: convenience check, `locate(p)` distance within `half_width`. Does a full search (no hint).

**`cast_rays(origin, angles, max_range, hint=None)`**: for each absolute ray angle, the distance to the nearest road-edge crossing, clipped to `max_range`. It solves ray/segment intersection for every edge segment at once (2D cross products). With a `hint`, it only tests edge segments within the window around the car (same window on both edges).

### Helpers
**`_cross(a, b)`**: 2D cross product along the last axis (used by `cast_rays`).

**`_resample_closed(pts, n)`**: takes a closed polyline and returns `n` points equally spaced in arc length. Every generator ends with this so segments are even.

**`_is_valid(center, width)`**: the quality gate for a candidate centerline.
1. **Corner check**: the largest curvature must stay below `1 / (TRACK_MIN_CURVE_RADIUS x half-width)`, i.e. no corner tighter than the road can physically follow.
2. **Separation check**: points that are more than 4 widths apart *along* the track must be at least `TRACK_MIN_SEPARATION x width` apart *in space*, so different parts of the road never touch.

### Circuit generator (`TRACK_STYLE = "circuit"`, the default)
The idea: pick a random blob of grid cells, take its outline as the track, then chamfer and round the corners.

**`_cells_ok(cells, W, H)`**: accepts a set of grid cells only if its outline is a single simple loop: no cells touching only at a diagonal (pinch points) and no holes (every empty cell, in a grid padded by one, must be reachable from outside).

**`_grow_cells(rng)`**: picks a grid size and a target cell count, then grows a connected set one neighbour at a time. With probability `TRACK_SNAKE_P` the next cell attaches to the most recently added cell (long winding corridors); otherwise to a random existing cell (blobbier). Returns `(cells, W, H)`.

**`_boundary_loop(cells)`**: walks the outline of the cell set and returns its corner vertices in order (grid coordinates), with collinear points removed. Returns `None` if the outline is not one clean loop.

**`_chamfer(pts, rng)`**: with probability `TRACK_CHAMFER_P`, replaces a 90-degree corner by two 45-degree corners (only if both adjacent edges are long enough). This is what produces diagonal sections.

**`_round_corners(pts, samples=60)`**: replaces every corner by a quadratic Bezier curve. The curve starts and ends at most half way along each adjacent edge (capped by `TRACK_CORNER_RADIUS`), so neighbouring corners never overlap and the curve is tangent to the straights (smooth). 60 samples per corner keeps the polyline fine enough that curvature checks are accurate.

**`_orient_and_start(center, rng)`**: randomly reverses the driving direction, then rotates the point list so index 0 (the start line) sits in the middle of the longest nearly-straight stretch.

**`_generate_circuit(seed)`**: the full pipeline, repeated until a candidate passes `_is_valid` (up to `TRACK_MAX_TRIES`): grow cells, extract outline, require a sensible corner count, assign random column widths and row heights (so straights have varied length), jitter the corners, chamfer, round, resample to `TRACK_POINTS`, validate, orient and start, centre on the origin, return a `Track`.

### Blob generator (`TRACK_STYLE = "blob"`)
**`_generate_blob(seed)`**: the original generator. A radius function `1 + sum of cosine harmonics (k = 2..6)` around a circle, scaled by `TRACK_BASE_RADIUS`, rejected until valid. Smooth and easy; kept for comparison and as a possible curriculum start.

### Entry point
**`generate_track(seed, style=None)`**: deterministic; the same seed and style always give the same track. Dispatches on `style` (default `config.TRACK_STYLE`).

**`__main__`**: `python track.py [circuit|blob]` renders a 12-track preview to `track_preview.png` (needs matplotlib).

---

## 4. `env.py`: one car (Gymnasium)

### `class FlyRaceEnv(gym.Env)`
A standard Gymnasium environment. Used for keyboard driving, watching a policy, evaluation, and as the reference the batched race is checked against. Observation space: `Box(0, 1, (6,))`. Action space: `Box([-1, 0, 0], [1, 1, 1])`.

**`__init__(render_mode=None, max_steps=None)`**: `max_steps` defaults to `config.MAX_STEPS` (3000). Training uses a shorter cap via the batched race instead.

**`reset(seed=None, options=None)`**: builds the track for `seed` (same seed, same track; with no seed, draws one from the env's own RNG), or uses `options={"track": Track}` if you pass a prebuilt one. Places the car at the start with `START_SPEED`, zeroes progress and the stall counter, casts the first rays, and returns `(obs, info)`.

**`step(action)`**: one physics step.
1. Clip the action; update speed from throttle, brake and drag; clip to `[0, MAX_SPEED]`.
2. Turn rate is `steer x MAX_TURN_RATE`, scaled down below `STEER_SPEED_REF` so the car cannot spin on the spot. Update heading, then position.
3. `Track.locate` (with the previous segment as a hint) gives the new arc length; the change since last step, wrapped to be within half a lap, is that step's progress `delta`.
4. **Crash** if the distance to the centerline exceeds `half_width`. **Lap complete** if total progress reaches the track length. **Stall** counter increases when progress per step is not above `STALL_MIN_PROGRESS`; the episode is truncated at `STALL_STEPS`. Also truncated at `max_steps`.
5. Reward = `REWARD_LAP x delta / length + REWARD_TIME`, plus `REWARD_CRASH` if crashed.
6. Returns `(obs, reward, terminated, truncated, info)`.

**`_cast()`**: rays from the car at `heading + ray angles`, using the segment hint.

**`_obs()`**: ray distances divided by `RAY_RANGE`, plus `speed / MAX_SPEED` if `INCLUDE_SPEED_OBS`. Float32.

**`_info(crashed, lap_done)`**: dict with `progress` (fraction 0..1), `crashed`, `lap_complete`, `speed`, `track_seed`.

**`render()`**: lazily creates a `Renderer` (so pygame is only imported when you render) and draws the current state with a small HUD (seed, step, progress, speed, last steer/gas/brake).

**`close()`**: shuts the renderer down.

---

## 5. `batch_env.py`: all cars at once

### `class BatchRace`
Same physics, rewards and sensors as `env.py`, but for B = (candidates x tracks) episodes at once, written as batched array operations. This is what makes training fast: there is no Python loop over cars and (on the GPU) no copying back to the CPU each step. Episode `b` races track `b % T` (candidate-major ordering, matching `FlyBrain.set_population`). It works on whichever backend array type the brain uses (numpy or torch), through the shared backend methods in `model.py`.

**`__init__(be, tracks, n_candidates, max_steps=None)`**: stacks every track's arrays into `(T, ...)` tensors, picks the search-window sizes from the track with the shortest segments, builds the per-episode track index, and calls `reset()`. `be` is the brain's backend object.

**`reset()`**: puts every car on its start line, zeroes progress, reward, stall and step counters, marks all episodes alive, casts the first rays, returns the first observations.

**`step(actions)`**: one step for all cars.
- Physics and progress exactly as in `env.py` (gathering the nearby centerline segments by `hint`, taking the arg-min distance).
- Computes crash, lap-complete, stall and truncation flags per episode.
- **Commits changes only to episodes that were still alive** (a mask blends new and old values), so finished episodes are frozen: they stop collecting reward and their results stay fixed.
- Casts rays and returns the new observations.

**`_cast()`**: batched ray casting. For each episode it gathers the edge segments in its window, then computes all ray/segment intersections as `(B, rays, segments)` arrays. Rays that hit nothing get a very large value and are clipped to `RAY_RANGE`.

**`_obs()`**: rays / `RAY_RANGE`, plus speed.

**`any_alive()`**: whether any episode is still running (this is the one device synchronisation point; training checks it every 10 steps).

**`results()`**: per-candidate means over its T tracks: reward, progress, lap rate (numpy).

**`__main__` self-test**: `python batch_env.py --device cuda|cpu|numpy`. Races a few random fly candidates both batched and one car at a time with `env.py` and prints `PASS` if rewards agree. Run it on any new machine or after changing physics.

---

## 6. `render.py`: pygame drawing

### `class Renderer`
**`__init__(mode)`**: starts pygame and creates a window (`"human"`) or an off-screen surface (`"rgb_array"`).

**`_fit(track)`**: computes the scale and offset that fit the whole track into the window with a margin.

**`_to_screen(p)`**: world coordinates to screen pixels.

**`_build_background(track)`**: pre-renders the static road once per track: the road as many small quads, white edge lines, and a yellow start line. Reused every frame.

**`draw(track, pos, heading, ray_dist, hud)`**: blits the background, draws the 5 rays with dots at their ends, the car as a rotated rectangle with a white nose dot, and the HUD text. In `"human"` mode it flips the display and limits the frame rate; in `"rgb_array"` mode it returns the frame as an array. It rebuilds the background if the track changed.

**`close()`**: shuts pygame down.

---

## 7. `connectome.py`: the wiring

Reads the connectome (FlyWire Codex format) and turns it into one signed sparse matrix.

### `class Connectome` (dataclass)
Holds `W` (N x N float32 sparse matrix), `meta` (a DataFrame: one row per neuron with `root_id`, `super_class`, `cls`, `side`, `nt`), and `sign` (+1 / -1 per neuron). `n` is the neuron count.

### `load_connectome(neurons_csv=None, connections_csv=None, min_syn=None, cache=None, verbose=True)`
1. Reads `neurons.csv` and keeps the columns it needs. Neurotransmitter sign: **ACH = +1 (excitatory), GLUT and GABA = -1 (inhibitory), unknown = +1**.
2. If a valid cache exists (same `min_syn` and neuron count) it loads that, in about 0.1 s.
3. Otherwise reads `connections_princeton.csv`, **sums synapses across brain regions** for each neuron pair, drops pairs with fewer than `min_syn` synapses (and neurons not in the neuron table), then builds `W[post, pre] = sign(pre) x synapses / total synapses onto post`. Each neuron's inputs therefore sum to 1 in absolute value. Saves the cache.

So `W @ activity` gives the input each neuron receives from the rest of the network. The largest eigenvalue of `W` is about 1, which is why the recurrent scale `g` is a learned parameter.

### `select_interface(conn, seed=None)`
Chooses which neurons receive the sensors and which are read out (fixed by `INTERFACE_SEED`). Returns a dict of index arrays into `W`:
- `inputs` (n_channels, `IN_PER_CHANNEL`): each sensor channel (5 rays + speed) gets its own random set of **descending neurons** (the cells that carry brain commands into the nerve cord).
- Output groups of `OUT_PER_GROUP` **motor neurons** each: `steer_left` (leg motor neurons on the left), `steer_right` (leg motor neurons on the right), `gas` (other leg motor neurons, either side), `brake` (non-leg motor neurons: wing, haltere, neck, abdomen).

The inner helper `pick(mask, exclude)` samples a group from a pool without reusing neurons already chosen.

**`__main__`**: `python connectome.py` loads the data, prints sizes and group shapes, and estimates the largest eigenvalue of `W`.

---

## 8. `model.py`: policies

Every policy exposes the same interface, so `train.py`, `evaluate.py` and `inference.py` do not care what is inside:

```
n_params, init_params(rng), set_params(vec), reset(), act(obs) -> [steer, gas, brake]
```

### Module helpers
**`nominal_obs()`**: the observation for "driving straight in the middle of the road", computed from the ray angles, road width and range, so its length always matches the sensors. Used as the fly brain's readout baseline.

**`_sigmoid(x)`**: numpy logistic function.

### `class DummyPolicy`
A tiny MLP (6 inputs, 8 tanh hidden units, 3 outputs, 83 parameters) that tests the whole pipeline.
- **`__init__(hidden=8)`**: records the weight shapes.
- **`init_params(rng)`**: small random weights with output biases `[0, 1, -1]` (no steering, some gas, no brake).
- **`set_params(vec)`**: splits a flat vector into `W1, b1, W2, b2`.
- **`reset()`**: nothing (stateless).
- **`act(obs)`**: `tanh` steering, `sigmoid` gas and brake.

### Backends: `_NumpyBackend` and `_TorchBackend`
Two small classes with the same methods, so the brain and `batch_env.py` are written once and run on either numpy/scipy (CPU) or PyTorch (GPU). The methods:

| Method(s) | Purpose |
|---|---|
| `zeros`, `array`, `asint`, `to_numpy` | Create arrays on the backend / convert back to numpy |
| `spmm(r)` | Sparse matrix `W` times dense activity `r` (the expensive operation) |
| `relu_tanh(x)` | `tanh(relu(x))`: the bounded, non-negative activation |
| `set_rows(ext, vals)` | Write input currents into the driven neurons' rows |
| `take`, `take_along`, `repeat_cols` | Index / gather / repeat helpers |
| `cat`, `stack`, `cos`, `sin`, `sqrt`, `abs`, `tanh`, `clip`, `where`, `cast_float`, `argmin`, `amin`, `any_true` | Generic array ops used by `batch_env.py` |
| `readout(r, r0, wout, bout)` | Output-neuron activity **minus the nominal baseline**, weighted and summed per output group: shape `(B, 4)` |
| `controls(o)` | Turns the 4 readouts into `[steer, gas, brake]`: `steer = tanh(o_right - o_left)`, `gas = sigmoid(o_gas)`, `brake = sigmoid(o_brake)` |

`_TorchBackend.__init__` builds `W` as a CUDA CSR sparse tensor (falling back to COO if CSR is not supported) and disables gradients.

**`_make_backend(device, W, in_flat, out_flat)`**: `"auto"` picks CUDA if torch can see a GPU, otherwise numpy; `"cuda"` / `"cpu"` force torch; `"numpy"` forces the numpy path.

### `class FlyBrain`
A leaky **rate model** on the connectome, simulating B independent episodes in parallel. Activity `r` is a matrix (neurons x episodes). Each update:

```
r  <-  (1 - alpha) * r  +  alpha * tanh( relu( g * (W @ r)  +  input + bias ) )
```
repeated `BRAIN_SUBSTEPS` times per car step. **The wiring `W` is never changed.**

**Parameter vector (276 numbers):** `[s, bias, input gains (6 x 25 = 150), readout weights (4 x 30 = 120), output biases (4)]`.
- `g = BRAIN_G_MAX x sigmoid(s)` is the recurrent scale (the strength of the wiring's feedback).
- Input gains and readout weights are multiplied by `BRAIN_INPUT_SCALE` and `BRAIN_READOUT_SCALE`, so a search step of about 0.3 is a sensible size.
- The first two output biases (steering left/right) are forced to zero so steering is exactly straight at the nominal input.

**`__init__(device="auto", conn=None)`**: loads the connectome, picks the interface, computes the parameter count, builds the backend.

**`init_params(rng)`**: a starting vector: `s = -0.3` (so `g` is about 10, a responsive regime), random input gains (std 1), small readout weights (std 0.1), output biases for a gentle cruise (gas 0.5, brake -1.5).

**`set_population(params, n_tracks=1)`**: `params` is `(P, n_params)`; each candidate is repeated for `n_tracks` episodes (candidate-major). Decodes the vectors into per-episode tensors (`g`, bias, input gains, readout weights, output biases) and marks the baseline as stale.

**`_drive(obs)`**: converts an observation `(B, 6)` into the input current for every neuron: each channel's value is multiplied by that channel's per-neuron gains and written to its 25 descending neurons. Raises a clear error if the observation length does not match the brain.

**`_update(drive)`**: runs `BRAIN_SUBSTEPS` network updates (the equation above).

**`_settle()`**: runs the network on `nominal_obs()` for `BRAIN_SETTLE_STEPS` car-steps and stores the result as the baseline `r0`.

**`reset()`**: starts an episode from the settled baseline state (settling first if the parameters changed).

**`select(idx)`**: keeps only the listed episodes (columns); used by the reference runner to drop finished episodes.

**`act_t(obs)`**: the main entry point: backend array in, backend array out. Runs `_drive`, `_update`, then `readout` and `controls`. Everything stays on the device.

**`act(obs)`**: the same, with numpy in and numpy out (for single-episode code).

**Why the baseline matters.** The readout looks at activity *relative to the nominal state*. At nominal input the action equals the output biases exactly (steering 0), and the network only has to learn *deviations* caused by what the sensors see. Without this, a constant offset in the network's activity drowned out the sensor signal and every random candidate steered hard from the first step.

### `class FlyPolicy`
Wraps one column of a `FlyBrain` so it looks like any other single-episode policy (`DummyPolicy`'s interface). `set_params(vec)` loads one candidate; `reset()` and `act(obs)` forward to the brain with batch size 1. Used by `evaluate.py` and `inference.py`.

### `make_policy(name, device="auto")`
Factory: `"dummy"` or `"fly"`.

---

## 9. `es.py`: CMA-ES

### `class CMAES`
A compact implementation of the standard CMA-ES (covariance matrix adaptation evolution strategy). It **minimizes** a cost. No gradients are needed, which is why it suits a simulator that is not differentiable.

**`__init__(x0, sigma0=0.5, popsize=None, seed=None)`**: `x0` is the starting mean, `sigma0` the initial step size. Sets the standard strategy constants (weights, learning rates, damping) and starts with an identity covariance.

**`ask()`**: draws `popsize` candidate vectors `mean + sigma x (random sample shaped by the covariance)` and returns them as an array.

**`tell(X, costs)`**: takes the candidates and their costs. Keeps the best half, moves the mean toward them (weighted), updates the two evolution paths, adapts the covariance matrix (so the search stretches along directions that have been working), adapts the global step size `sigma`, and re-computes the covariance's eigen-decomposition.

`es.mean` is the current best estimate of the optimum; `train.py` saves it as the checkpoint.

---

## 10. `utils.py`

**`set_seed(seed)`**: seeds python and numpy.

**`get_track_seeds(split, n=None)`**: seeds for `"train"`, `"val"` or `"test"` (first `n` if given).

**`run_episode(env, policy, track_seed)`**: one full episode of a policy in a single-car `FlyRaceEnv`. Returns a dict: `seed`, `reward`, `progress`, `lap`, `crashed`, `steps`. Used by `evaluate.py` and by the dummy-policy trainer.

**`save_params(path, params, **meta)`** / **`load_params(path)`**: checkpoints as `.npz` (the parameter vector plus metadata such as generation and validation reward).

**`run_population(brain, params, seeds, max_steps=None)`**: **the training scorer.** Races every candidate on every track in one `BatchRace`:
1. Generate the tracks once (shared by all candidates).
2. Build the race, set the brain's population, reset.
3. Loop: `obs = race.step(brain.act_t(obs))`, checking every 10 steps whether anything is still alive.
4. Return one dict per candidate (`reward`, `progress`, `laps`: means over the tracks). Timing goes to `run_population.last_stats`.

**`run_population_scalar(...)`**: the slow reference version of the above (one Python env per car). Kept only for cross-checking the batched race.

---

## 11. `train.py`: training

**Usage:** `python train.py --policy fly` (or `dummy`). Flags: `--generations`, `--popsize`, `--tracks`, `--sigma`, `--eval-every`, `--max-steps`, `--device auto|cuda|cpu|numpy`, `--workers` (dummy only), `--seed`.

**`_init_worker(policy_name)`**, **`_score_candidate(args)`**: used only by the dummy policy, which is scored with a CPU process pool (one env and policy per worker; each candidate runs its tracks and returns mean reward, progress and lap rate).

**`main()`**
1. Parse arguments, seed everything, build the policy, create `CMAES` starting from `policy.init_params`.
2. Choose how to score: the fly brain uses `run_population` (batched, one process); the dummy uses the process pool.
3. Each generation: draw fresh training tracks, ask CMA-ES for candidates, score them all on those same tracks, **tell** CMA-ES the negative rewards (it minimizes), print a line.
4. Every `--eval-every` generations, score the current mean on the **validation** tracks; if it is the best so far, save it (`<policy>_params.npz`). Test tracks are never touched.
5. Ctrl-C is safe: the best checkpoint so far is already on disk.

**Reading a log line:** `mean`/`best` are rewards over the population; `progress` and `laps` describe the best candidate on the training tracks; `VAL ...` is the validation score of the distribution mean; `*saved*` marks a new best checkpoint; `[N sim steps, X s]` is the batched race's length and duration.

---

## 12. `evaluate.py`: one-shot test

**`main()`**: loads `<policy>_params.npz`, then for each track in the chosen split (default: the 20 **test** tracks) runs exactly one episode with `run_episode`. Prints a per-track row (seed, `LAP` / `crashed` / `timeout`, progress, lap time) and a summary: laps completed, mean progress, mean lap time of completed laps. Flags: `--policy`, `--params`, `--split test|val|train`, `--n`, `--device`.

---

## 13. `inference.py`: watch or drive

**Usage:** `python inference.py` (keyboard), `python inference.py --policy fly --seed 100005`.

### `class KeyboardDriver`
Turns held keys into smooth controls.
- **`handle(event)`**: records key-down / key-up events (more reliable than polling).
- **`_down(keys)`**: 1 if any of the keys is held, else 0.
- **`_approach(cur, target, rate)`**: moves a control toward its target at a limited rate (so holding a key feels like a pedal or steering wheel).
- **`action()`**: arrows or WASD give steer, gas and brake; returns `[steer, gas, brake]`.

### `main()`
Builds the env in `"human"` mode and optionally a trained policy (loaded from `--params`, default `<policy>_params.npz`). The loop handles keys (`N` new random track, `R` restart this track, `ESC` quit), gets an action from the policy or keyboard, steps the env, and when an episode ends prints the result (`LAP COMPLETE` / `crashed` / `timed out`) and restarts. While watching a policy it moves on to a new random track after each episode.

---

## 14. Housekeeping files

- **`README.md`**: setup and run commands, track styles, file table.
- **`requirements.txt`**: numpy, scipy, pandas, gymnasium, pygame, torch (install the CUDA build of torch from pytorch.org for GPU use).
- **`.gitignore`**: ignores caches, editor files, logs and `data/` (the connections CSV is about 160 MB, over GitHub's 100 MB file limit). Small checkpoints (`*_params.npz`) are tracked.

---

## 15. Where to change what

| You want to... | Change |
|---|---|
| Harder or easier tracks | `TRACK_*` in `config.py` (cells, snake, width, chamfer), or `TRACK_STYLE = "blob"` |
| A different road width | `TRACK_WIDTH` (the corner and separation rules scale with it) |
| Faster or slower car | `MAX_SPEED`, `ACCEL`, `BRAKE`, `MAX_TURN_RATE` |
| Different sensors | `RAY_ANGLES_DEG`, `RAY_RANGE`, `INCLUDE_SPEED_OBS` (the brain adapts automatically) |
| A different reward | `REWARD_*` (keep progress dominant) |
| More expressive fly interface | `IN_PER_CHANNEL`, `OUT_PER_GROUP` (more parameters) |
| Faster brain simulation | lower `BRAIN_SUBSTEPS`; raise `MIN_SYN` for a sparser wiring matrix |
| Faster or more stable training | `--popsize`, `--tracks`, `--max-steps`, `ES_SIGMA0` |
| A different wiring dataset | `connectome.py` (`load_connectome` and `select_interface`) |
| A new kind of policy | add a class with the policy interface to `model.py` and register it in `make_policy` |

---

## 16. Verification and known limits

- `python batch_env.py --device <your device>` checks that the batched race matches the single-car env. It should print `PASS`.
- The windowed track queries were checked against the full-track versions on thousands of random states (no mismatches); if you change road width, ray range or track generation, that check is worth repeating.
- A simple hand-written ray-following driver can finish the generated tracks, so they are physically drivable.
- The CMA-ES, track and batched-race code were exercised on the CPU/numpy path in development; the GPU path was validated by running training on a real GPU.
- Results depend on which neurons are chosen as inputs and outputs (`INTERFACE_SEED`); a different seed is a different fly interface.