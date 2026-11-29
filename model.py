import numpy as np

import config
from connectome import load_connectome, select_interface


def nominal_obs() -> np.ndarray:
	"""Observation for 'driving straight in the middle of the road', derived from the sensor
	setup (ray angles, road width, range) so it always has the right lenght."""
	half = config.TRACK_WIDTH / 2.0
	rays = []
	for a in config.RAY_ANGLES_RAD:
		s = abs(np.sin(a))
		d = half / s if s > 1e-6 else 0.9 * config.RAY_RANGE
		rays.append(min(d, config.RAY_RANGE) / config.RAY_RANGE)
	if config.INCLUDE_SPEED_OBS:
		rays.append(0.4)
	return np.array(rays, dtype=np.float32)

def _sigmoid(x):
	return 1.0 / (1.0 + np.exp(-x))

class DummyPolicy:
	name = "dummy"

	def __init__(self, hidden: int = 8):
		n_in, n_out = config.OBS_DIM, 3
		self.shapes = [(n_in, hidden), (hidden,), (hidden, n_out), (n_out,)]
		self.n_params = int(sum(np.prod(s) for s in self.shapes))
		self.set_params(np.zeros(self.n_params))

	def init_params(self, rng: np.random.Generator) -> np.ndarray:
		p = rng.normal(0.0, 0.3, self.n_params)
		p[-3:] = [0.0, 1.0, -1.0]
		return p

	def set_params(self, vec: np.ndarray) -> None:
		parts, i = [], 0
		for s in self.shapes:
			k = int(np.prod(s))
			parts.append(np.asarray(vec[i: i+ k]).reshape(s))
			i += k
		self.W1, self.b1, self.W2, self.b2 = parts

	def reset(self) -> None:
		pass

	def act(self, obs: np.ndarray) -> np.ndarray:
		h = np.tanh(obs @ self.W1 + self.b1)
		o = h @ self.W2 + self.b2
		return np.array([np.tanh(o[0]), _sigmoid(o[1]), _sigmoid(o[2])])

# Fly brain

class _NumpyBackend:
	name = "numpy"

	def __init__(self, W, in_flat, out_flat):
		self.W, self.in_idx, self.out_idx = W.tocsr(), in_flat, out_flat

	def zeros(self, shape):
		return np.zeros(shape, dtype=np.float32)

	def array(self, x):
		return np.asarray(x, dtype=np.float32)

	def spmm(self, r):
		return self.W @ r

	def relu_tanh(self, x):
		return np.tanh(np.maximum(x, 0.0))

	def set_rows(self, ext, vals):
		ext[self.in_idx] = vals
		return ext

	def take(self, x, idx, axis):
		return np.take(x, idx, axis=axis)

	def asint(self, x):
		return np.asarray(x, dtype=np.int64)

	def cat(self, xs, axis):
		return np.concatenate(xs, axis=axis)

	def stack(self, xs, axis):
		return np.stack(xs, axis=axis)

	def cos(self, x): return np.cos(x)
	def sin(self, x): return np.sin(x)
	def sqrt(self, x): return np.sqrt(x)
	def abs(self, x): return np.abs(x)
	def tanh(self, x): return np.tanh(x)

	def clip(self, x, lo=None, hi=None):
		return np.clip(x, lo, hi)

	def where(self, c, a, b):
		return np.where(c, a, b)

	def cast_float(self, mask):
		return mask.astype(np.float32)

	def argmin(self, x, axis):
		return np.argmin(x, axis=axis)

	def amin(self, x, axis):
		return x.min(axis=axis)

	def take_along(self, x, idx, axis):
		return np.take_along_axis(x, idx, axis=axis)

	def any_true(self, mask):
		return bool(mask.any())

	def to_numpy(self, x):
		return np.asarray(x)

	def repeat_cols(self, x, k):
		return np.repeat(x, k, axis=1)

	def controls(self, o):
		steer = np.tanh(o[:, 1] - o[:, 0])
		gas = 1.0 / (1.0 + np.exp(-o[:, 2]))
		brake = 1.0 / (1.0 + np.exp(-o[:, 3]))
		return np.stack([steer, gas, brake], axis=1)

	def readout(self, r, r0, wout, bout):
		B, G, M = wout.shape
		a = (r[self.out_idx] - r0[self.out_idx]).T.reshape(B, G, M)
		return (a * wout).sum(-1) + bout

class _TorchBackend:
	def __init__(self, W, in_flat, out_flat, device):
		import torch
		torch.set_grad_enabled(False)
		self.t, self.dev = torch, torch.device(device)
		self.name = f"torch-{device}"
		W = W.tocsr()

		try:
			self.W = torch.sparse_csr_tensor(
				torch.from_numpy(W.indptr.astype(np.int64)), torch.from_numpy(W.indices.astype(np.int64)),
				torch.from_numpy(W.data), size=W.shape).to(self.dev)
			torch.sparse.mm(self.W, torch.zeros(W.shape[1], 2, device=self.dev))
		except Exception:
			coo = W.tocoo()
			idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
			self.W = torch.sparse_coo_tensor(idx, torch.from_numpy(coo.data), W.shape).coalesce().to(self.dev)
		self.in_idx = torch.from_numpy(in_flat.astype(np.int64)).to(self.dev)
		self.out_idx = torch.from_numpy(out_flat.astype(np.int64)).to(self.dev)

	def zeros(self, shape):
		return self.t.zeros(shape, dtype=self.t.float32, device=self.dev)

	def array(self, x):
		return self.t.as_tensor(np.asarray(x, dtype=np.float32), device=self.dev)

	def spmm(self, r):
		return self.t.sparse.mm(self.W, r)

	def relu_tanh(self, x):
		return self.t.tanh(self.t.relu(x))

	def set_rows(self, ext, vals):
		ext[self.in_idx] = vals
		return ext

	def take(self, x, idx, axis):
		return x.index_select(axis, self.t.as_tensor(idx, dtype=self.t.int64, device=self.dev))

	def asint(self, x):
		return self.t.as_tensor(np.asarray(x, dtype=np.int64), device=self.dev)

	def cat(self, xs, axis):
		return self.t.cat(xs, dim=axis)

	def stack(self, xs, axis):
		return self.t.stack(xs, dim=axis)

	def cos(self, x): return self.t.cos(x)
	def sin(self, x): return self.t.sin(x)
	def sqrt(self, x): return self.t.sqrt(x)
	def abs(self, x): return self.t.abs(x)
	def tanh(self, x): return self.t.tanh(x)

	def clip(self, x, lo=None, hi=None):
		return self.t.clamp(x, min=lo, max=hi)

	def where(self, c, a, b):
		return self.t.where(c, a, b)

	def cast_float(self, mask):
		return mask.float()

	def argmin(self, x, axis):
		return x.argmin(dim=axis)

	def amin(self, x, axis):
		return x.amin(dim=axis)

	def take_along(self, x, idx, axis):
		return x.gather(axis, idx)

	def any_true(self, mask):
		return bool(mask.any().item())

	def to_numpy(self, x):
		return x.cpu().numpy()

	def repeat_cols(self, x, k):
		return x.repeat_interleave(k, dim=1)

	def controls(self, o):
		steer = self.t.tanh(o[:, 1] - o[:, 0])
		gas = self.t.sigmoid(o[:, 2])
		brake = self.t.sigmoid(o[:, 3])
		return self.t.stack([steer, gas, brake], dim=1)

	def readout(self, r, r0, wout, bout):
		B, G, M = wout.shape
		a = (r[self.out_idx] - r0[self.out_idx]).T.reshape(B, G, M)
		return (a * wout).sum(-1) + bout


def _make_backend(device, W, in_flat, out_flat):
	if device in ("auto", "cuda", "cpu"):
		try:
			import torch
			if device == "auto":
				device = "cuda" if torch.cuda.is_available() else "numpy"
			if device in ("cuda", "cpu"):
				return _TorchBackend(W, in_flat, out_flat, device)
		except ImportError:
			if device in ("cuda", "cpu"):
				raise
	return _NumpyBackend(W, in_flat, out_flat)

class FlyBrain:
	"""Leaky rate model on the connectome, simulation B independenet episodes in parallel.

	state r (N, B), each update: r <- (1-a) r + a * tanh(relu(g * W r + input + bias))
	Learned per candidate: recurrent scale g, global bias, an input gain for every
	(sensor channel, drive nueron), a readout weight for every (output group, neuron)
	and 4 output biases. The wiring W itself is never changed.
	"""
	name = "fly"
	GROUPS = ("steer_left", "steer_right", "gas", "brake")

	def __init__(self, device: str = "auto", conn=None):
		self.conn = conn or load_connectome()
		self.io = select_interface(self.conn)
		self.n_in, self.K = self.io["inputs"].shape
		self.M = len(self.io["gas"])
		assert all(len(self.io[g]) == self.M for g in self.GROUPS), "output groups must have equal size"
		in_flat = self.io["inputs"].reshape(-1)
		out_flat = np.concatenate([self.io[g] for g in self.GROUPS])
		self.n_params = 2 + self.n_in * self.K + len(self.GROUPS) * self.M + len(self.GROUPS)
		self.be = _make_backend(device, self.conn.W, in_flat, out_flat)
		self.N, self.B = self.conn.n, 0
		self.r0 = None

	def init_params(self, rng: np.random.Generator) -> np.ndarray:
		G = len(self.GROUPS)
		p = np.zeros(self.n_params)
		p[0] = -0.3															 # g ~ 10: responsive regime
		p[2:2 + self.n_in * self.K] = rng.normal(0.0, 1.0, self.n_in * self.K)  # input gains
		start = 2 + self.n_in * self.K
		p[start:start + G * self.M] = rng.normal(0.0, 0.1, G * self.M)		  # readout weights
		p[-G:] = [0.0, 0.0, 0.5, -1.5]										  # some gas, no brake
		return p

	def set_population(self, params: np.ndarray, n_tracks: int = 1) -> None:
		"""params (P, n_params); every candidate is repeated for n_Tracks episodes (candidate-major)."""
		p = np.repeat(np.atleast_2d(np.asarray(params, dtype=np.float64)), n_tracks, axis=0)
		B, G = len(p), len(self.GROUPS)
		i = 2 + self.n_in * self.K
		be = self.be
		self.g = be.array(config.BRAIN_G_MAX / (1.0 + np.exp(-p[:, 0])))[None, :]
		self.bias = be.array(p[:, 1])[None, :]
		self.gin = be.array(p[:, 2:i]. T * config.BRAIN_INPUT_SCALE)			# (n_in*K, B)
		self.wout = be.array(p[:, i:i + G * self.M].reshape(B, G, self.M) * config.BRAIN_READOUT_SCALE)
		bout = p[:, -G:].copy()
		bout[:, :2] = 0.0
		self.bout = be.array(bout)
		self.B = B
		self.r0 = None

	def _drive(self, obs):
		be = self.be
		if obs.shape[1] != self.n_in:
			raise ValueError(f"observation has {obs.shape[1]} values but the brain expects {self.n_in}"
							 f"(check RAY_ANGLES_DEG / INCLUDE_SPEED_OBS in config.py)")
		obs_rep = be.repeat_cols(obs, self.K)
		ext = be.set_rows(be.zeros((self.N, self.B)), self.gin * obs_rep.T)
		return ext + self.bias

	def _update(self, drive):
		be, a = self.be, config.BRAIN_ALPHA
		for _ in range(config.BRAIN_SUBSTEPS):
			self.r = (1.0 - a) * self.r + a * be.relu_tanh(be.spmm(self.r) * self.g + drive)

	def _settle(self) -> None:
		"""Run the network on the nominal observation; the result is the readout baseline,
		so steering/gas/brake sit at their biases when 'driving straight mid-road'."""
		be = self.be
		nominal = be.array(np.tile(nominal_obs(), (self.B, 1)))
		self.r = be.zeros((self.N, self.B))
		drive = self._drive(nominal)
		for _ in range(config.BRAIN_SETTLE_STEPS):
			self._update(drive)
		self.r0 = self.r

	def reset(self) -> None:
		if self.r0 is None or self.r0.shape[1] != self.B:
			self._settle()
		self.r = self.r0

	def select(self, idx: np.ndarray) -> None:
		"""keep only the episodes (columns) in idx - used to drop finished episodes."""
		take = self.be.take
		self.g, self.bias = take(self.g, idx, 1), take(self.bias, idx, 1)
		self.gin = take(self.gin, idx, 1)
		self.wout, self.bout = take(self.wout, idx, 0), take(self.bout, idx, 0)
		self.r, self.r0 = take(self.r, idx, 1), take(self.r0, idx, 1)
		self.B = len(idx)

	def act_t(self, obs):
		"""obs: bakend array (B, n_in) -> backend array (B, 3) = [steet, gas, brake].
		Everything stays on the backend device (no CPU round trip)."""

		self._update(self._drive(obs))
		return self.be.controls(self.be.readout(self.r, self.r0, self.wout, self.bout))

	def act(self, obs: np.ndarray) -> np.ndarray:
		"""numpy in / numpy out version of act_t (used by single-episode code)."""
		out = self.act_t(self.be.array(np.asarray(obs, dtype=np.float32)))
		return np.asarray(self.be.to_numpy(out), dtype=np.float64)


class FlyPolicy:
	"""Single-episode wrapper around FlyBrain (same interface as DummyPolicy)."""
	name = "Fly"

	def __init__(self, device: str = "auto", brain: FlyBrain | None = None):
		self.brain = brain or FlyBrain(device)
		self.n_params = self.brain.n_params
		self.set_params(np.zeros(self.n_params))

	def init_params(self, rng):
		return self.brain.init_params(rng)

	def set_params(self, vec) -> None:
		self.brain.set_population(np.asarray(vec)[None, :], 1)

	def reset(self) -> None:
		self.brain.reset()

	def act(self, obs):
		return self.brain.act(np.asarray(obs)[None, :])[0]


def make_policy(name: str, device: str = "auto"):
	if name == "dummy":
		return DummyPolicy()
	if name == "fly":
		return FlyPolicy(device)
	raise ValueError(f"Unknown policy '{name}'")