import numpy as np

import config

def _cross(a, b):
	"""2D cross product along the last axis."""
	return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

class Track:
	def __init__(self, center: np.ndarray, width: float, seed: int):
		self.seed = seed
		self.width = float(width)
		self.half_width = self.width / 2.0
		self.center = center
		self.n = len(center)

		nxt = np.roll(center, -1, axis=0)
		self.seg_vec = nxt - center
		self.seg_len = np.linalg.norm(self.seg_vec, axis=1)
		self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
		self.length = float(self.seg_len.sum())

		tang = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
		tang /= np.linalg.norm(tang, axis=1, keepdims=True)
		self.tangent = tang
		normal = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
		self.left = center + normal * self.half_width
		self.right = center - normal * self.half_width

		la, lb = self.left, np.roll(self.left, -1, axis=0)
		ra, rb = self.right, np.roll(self.right, -1, axis=0)
		self._edge_a = np.concatenate([la, ra])
		self._edge_s = np.concatenate([lb - la, rb -ra])

		# Search window (in segments) so queries only look near the car, not at whole track
		ds = self.length / self.n
		wl = int(np.ceil(120.0 / ds))
		wr = int(np.ceil(1.6 * config.RAY_RANGE / ds))

		self._win_loc = np.arange(-wl, wl + 1) if 2 * wl + 1 < self.n else None
		self._win_ray = np.arange(-wr, wr + 1) if 2 * wr + 1 < self.n else None

		self.start_pos = center[0].copy()
		self.start_heading = float(np.arctan2(tang[0, 1], tang[0, 0]))

	def locate(self, p: np.ndarray, hint: int | None = None):
		"""Project a point on centerline.
		
		With `hint` (the segment index from previous call) only nearby segments are
		searches, which is much faster. Returns (arc_length_position, distance, segment_index)
		"""
		if hint is None or self._win_loc is None:
			ids, c, sv, sl = None, self.center, self.seg_vec, self.seg_len
		else:
			ids = (hint + self._win_loc) % self.n
			c, sv, sl = self.center[ids], self.seg_vec[ids], self.seg_len[ids]
		ap = p - c
		t = np.clip((ap[:, 0] * sv[:, 0] + ap[:, 1] * sv[:, 1]) / (sl * sl), 0.0, 1.0)
		dx = p[0] - (c[:, 0] + sv[:, 0] * t)
		dy = p[1] - (c[:, 1] + sv[:, 1] * t)
		d = np.hypot(dx, dy)
		k = int(np.argmin(d))
		i = k if ids is None else int(ids[k])
		return float(self.cum[i] + t[k] * self.seg_len[i]), float(d[k]), i

	def is_on_track(self, p: np.ndarray) -> bool:
		return self.locate(p)[1] <= self.half_width

	def cast_rays(self, origin: np.ndarray, angles: np.ndarray, max_range: float, hint: int | None = None) -> np.ndarray:
		"""Distance from origin to the nearest road edge along each absolute angle.

		With `hint` (segment idx near the car) only edges segments nearby are tested.
		"""
		d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
		if hint is None or self._win_ray is None:
			edge_a, edge_s = self._edge_a, self._edge_s
		else:
			ids = (hint + self._win_ray) % self.n
			sel = np.concatenate([ids, ids + self.n])
			edge_a, edge_s = self._edge_a[sel], self._edge_s[sel]
		ao = edge_a[None, :, :] - origin
		s = edge_s[None, :, :]
		dd = d[:, None, :]
		denom = _cross(dd, s)
		with np.errstate(divide="ignore", invalid="ignore"):
			t = _cross(ao, s) / denom
			u = _cross(ao, dd) / denom
		ok = (np.abs(denom) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
		t = np.where(ok, t, np.inf)
		return np.minimum(t.min(axis=1), max_range)

# Generation
def _resample_closed(pts: np.ndarray, n: int) -> np.ndarray:
	"""Resample a closed polyline to n points spaces in arc length."""
	closed = np.vstack([pts, pts[:1]])
	seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
	s = np.concatenate([[0.0], np.cumsum(seg)])
	target = np.linspace(0.0, s[-1], n, endpoint=False)
	return np.stack([np.interp(target, s, closed[:, 0]), np.interp(target, s, closed[:, 1])], axis=1)

def _is_valid(center: np.ndarray, width: float) -> bool:
	n = len(center)
	nxt = np.roll(center, -1, axis=0)
	ds = np.linalg.norm(nxt - center, axis=1).mean()

	# Corners must not be tighter than the road is wide
	tang = nxt - center
	ang = np.arctan2(tang[:, 1], tang[:, 0])
	dang = np.abs((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi)
	curvature = dang / ds
	if curvature.max() > 1.0 / (config.TRACK_MIN_CURVE_RADIUS * width / 2.0):
		return False

	# differen parts of the loop must not touch
	dist = np.linalg.norm(center[:, None, :] - center[None, :, :], axis=2)
	idx = np.arange(n)
	gap = np.abs(idx[:, None] - idx[None, :])
	gap = np.minimum(gap, n - gap)
	far_along_track = gap * ds > 4.0 * width
	if far_along_track.any() and dist[far_along_track].min() < config.TRACK_MIN_SEPARATION * width:
		return False

	return True

def generate_track(seed: int) -> Track:
	"""Deterministically build a random valid track from an interger seed.

	The loop is r(theta) = R * (1 + sum_k a_k cos(k*theta + phi_k)): a few random
	low harmonic gives blobs, peanuts, triangle and lumpy shapes with corners
	of valid sharpness. Shapes that are too tight or touch themselves are rejected.
	"""
	rng = np.random.default_rng(seed)
	width = config.TRACK_WIDTH
	theta = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
	k_lo, k_hi = config.TRACK_HARMONICS
	a_k_end = 2.0
	for _ in range(config.TRACK_MAX_TRIES):
		amp = rng.uniform(*config.TRACK_SHAPE_AMPLITUDE)
		r = np.ones_like(theta)
		for k in range(k_lo, k_hi + 1):
			a_k = amp * rng.uniform(0.3, a_k_end) / k
			r += a_k * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
		r = config.TRACK_BASE_RADIUS * np.clip(r, 0.3, None)
		pts = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
		center = _resample_closed(pts, config.TRACK_POINTS)


		if _is_valid(center, width):
			center = center - center.mean(axis=0)
			return Track(center, width, seed)
		a_k_end = max(a_k_end - 0.01, 1.0)
	raise RuntimeError(f"Could not generate a valid track for seed {seed}")

if __name__ == "__main__":
	import matplotlib.pyplot as plt

	fig, axes = plt.subplots(3, 4, figsize=(12, 9))
	for ax, seed in zip(axes.ravel(), range(12)):
		t = generate_track(seed)
		ax.fill(*np.vstack([t.left, t.left[:1]]).T, color="none")
		ax.plot(*np.vstack([t.left, t.left[:1]]).T, "k", lw=1)
		ax.plot(*np.vstack([t.right, t.right[:1]]).T, "k", lw=1)
		ax.plot(*t.start_pos, "ro")
		ax.set_title(f"seed {seed} len {t.length:.0f}")
		ax.set_aspect("equal")
		ax.axis("off")
	plt.tight_layout()
	plt.savefig("track_preview.png")
	print("saved track_preview.png")