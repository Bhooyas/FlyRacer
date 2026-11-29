# FlyRacer

Can a fruit fly's wiring drive a car? A race simulation where a *Drosophila*
connectome (fixed wiring) is steered around randomly generated 2D tracks.
The fly trains on many tracks, then gets **one shot** at fresh, unseen ones.

See [CODE_GUIDE.md](CODE_GUIDE.md) for a function-level explanation of every file.

## Status
- [x] Step 1: track generator, Gymnasium env, pygame viewer (keyboard)
- [x] Step 2: dummy MLP controller, CMA-ES `train.py`, one-shot `evaluate.py`
- [x] Step 3: connectome brain (`connectome.py`, `model.py` FlyBrain), batched GPU training

## Setup
```
pip install -r requirements.txt
```

## Drive it yourself
```
python inference.py            # random track
python inference.py --seed 7   # specific track
```
Arrows: steer / throttle / brake. `N` new track, `R` retry, `ESC` quit.

## Train and evaluate (dummy MLP)
```
python train.py --policy dummy                 # CMA-ES on random tracks -> dummy_params.npz
python evaluate.py --policy dummy              # one attempt on each unseen test track
python inference.py --policy dummy             # watch it drive
```
Useful flags: `--generations`, `--popsize`, `--tracks`, `--workers`.
Checkpoints are chosen on validation tracks (`VAL_SEEDS`); test tracks are only used by `evaluate.py`.

## Train the fly (connectome brain)
Put `neurons.csv` and `connections_princeton.csv` in `data/` (first load builds a cache).
Install PyTorch with CUDA for GPU use (https://pytorch.org); without it the numpy backend works but is slow.
```
python connectome.py                           # inspect the connectome + I/O groups
python batch_env.py --device cuda              # self-test: batched race must match the single-car env
python train.py --policy fly                   # GPU if available (--device cuda / numpy)
python evaluate.py --policy fly                # one shot on unseen test tracks
python inference.py --policy fly               # watch it drive
```
Time the first generation, then tune `--popsize` and `--tracks` (episodes per generation = popsize x tracks).

## Tracks
`config.TRACK_STYLE = "circuit"` (default): random outline on a coarse grid with long straights,
hairpins, bays and chicanes, corners rounded, start line on the longest straight.
`"blob"` is the old smooth-loop generator (easier). Preview either with `python track.py circuit|blob`
(saves `track_preview.png`, needs matplotlib). Changing the style changes which tracks each seed gives.

## Env interface
- Observation: 5 ray distances (-60, -30, 0, 30, 60 deg) + speed, all in 0..1
- Action: `[steer (-1..1, +1 = right), accelerate (0..1), brake (0..1)]`
- `env.reset(seed=s)` always builds the same track for the same `s`
- Train seeds `0..999`, validation `50000..50009`, test `100000..100019` (see `config.py`)

## Files
| File | Purpose |
|---|---|
| `config.py` | every constant |
| `track.py` | random closed-spline track, ray casting |
| `env.py` | Gymnasium environment (one car; used for watching and evaluation) |
| `batch_env.py` | the same race for all cars at once as GPU tensors (used for training) |
| `render.py` | pygame drawing |
| `connectome.py` | load connectome -> signed sparse matrix, pick input/output neurons |
| `model.py` | policies: dummy MLP and the batched fly brain (rate model) |
| `es.py` | small CMA-ES implementation |
| `train.py` | CMA-ES training loop |
| `evaluate.py` | one-shot evaluation on unseen tracks |
| `inference.py` | viewer: keyboard or trained policy |
| `utils.py` | seeding, train/test seed split |