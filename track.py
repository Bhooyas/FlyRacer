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

def _generate_blob(seed: int) -> Track:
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

# Circuit Style
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))

def _cells_ok(cells: set, W: int, H: int) -> bool:
	"""The outline of `cells` must be one simple loop: no diagonal pinch points, no holes."""
	for (i, j) in cells:
		if (i + 1, j + 1) in cells and (i + 1, j) not in cells and (i, j + 1) not in cells:
			return False
		if (i + 1, j - 1) in cells and (i + 1, j) not in cells and (i, j - 1) not in cells:
			return False

	# every empty cell (in a grid padded by one) must be reachable from outside
	seen, stack = {(-1, -1)}, [(-1, -1)]
	while stack:
		i, j = stack.pop()
		for dx, dy in _DIRS:
			n = (i + dx, j + dy)
			if -1 <= n[0] <= W and -1 <= n[1] <= H and n not in cells and n not in seen:
				seen.add(n)
				stack.append(n)
	return len(seen) == (W + 2) * (H + 2) -len(cells)

def _grow_cells(rng):
	W = int(rng.integers(config.TRACK_GRID_W[0], config.TRACK_GRID_W[1] + 1))
	H = int(rng.integers(config.TRACK_GRID_H[0], config.TRACK_GRID_H[1] + 1))
	target = min(int(rng.integers(config.TRACK_CELLS[0], config.TRACK_CELLS[1] + 1)), W * H - 2)

	first = (int(rng.integers(W)), int(rng.integers(H)))
	order, cells = [first], {first}
	for _ in range(400):
		if len(cells) >= target:
			break
		base = order[-1] if rng.random() < config.TRACK_SNAKE_P else order[int(rng.integers(len(order)))]
		dx, dy = _DIRS[int(rng.integers(4))]
		c = (base[0] + dx, base[1] + dy)
		if c in cells or not (0 <= c[0] < W and 0 < c[1] < H):
			continue
		if _cells_ok(cells | {c}, W, H):
			cells.add(c)
			order.append(c)
	return cells, W, H

def _boundary_loop(cells: set):
	"""Corner verticies (grid coordinates) of the outline of `cells`, in order."""
	nxt = {}
	for (i, j) in cells:
		sides = (((i, j - 1), (i, j), (i + 1, j)),            # top
				 ((i + 1, j), (i + 1, j), (i +1, j + 1)),     # right
				 ((i, j + 1), (i + 1, j + 1), (i, j + 1)),    # bottom
				 ((i - 1, j), (i, j + 1), (i, j)))            # left
		for neighbour, a, b in sides:
			if neighbour not in cells:
				if a in nxt:
					return None
				nxt[a] = b
	start = next(iter(sorted(nxt)))
	loop, v = [start], nxt[start]
	while v != start:
		loop.append(v)
		v = nxt[v]
		if len(loop) > len(nxt):
			return None
	if len(loop) != len(nxt):
		return None
	keep = []
	for k, v in enumerate(loop):
		p, n = loop[k - 1], loop[(k + 1) % len(loop)]
		if (v[0] - p[0], v[1] - p[1]) != (n[0] - v[0], n[1] - v[1]):
			keep.append(v)
	return keep

def _chamfer(pts: np.ndarray, rng) -> np.ndarray:
	"""Randomly cut some corners into two 45-degree corners (give diagnol sections)."""
	out = []
	n = len(pts)
	for k in range(n):
		v, a, b = pts[k], pts[k - 1], pts[(k + 1) % n]
		l1, l2 = np.linalg.norm(a - v), np.linalg.norm(b - v)
		if rng.random() < config.TRACK_CHAMFER_P and min(l1, l2) > 110.0:
			c = 0.3 * min(l1, l2)
			out += [v + (a - v) / l1 * c, v + (b - v) / l2 * c]
		else:
			out.append(v)
	return np.array(out)

def _round_corners(pts: np.ndarray, samples: int = 60) -> np.ndarray:
	"""Replace every corner by a quadratic Bezier curve (smooth, never overlapping its neighbours)."""
	n = len(pts)
	t = np.linspace(0.0, 1.0, samples)[:, None]
	out = []
	for k in range(n):
		v, a, b = pts[k], pts[k - 1], pts[(k + 1) % n]
		l1, l2 = np.linalg.norm(v - a), np.linalg.norm(b - v)
		r = min(0.5 * l1, 0.5 * l2, config.TRACK_CORNER_RADIUS)
		p0, p2 = v + (a - v) / l1 * r, v + (b - v) / l2 * r
		out.append((1 - t) ** 2 * p0 + 2 * t * (1 - t) * v + t ** 2 * p2)
	return np.vstack(out)

def _orient_and_start(center: np.ndarray, rng) -> np.ndarray:
	"""Random driving direction; start line in the middle of the longest straight."""
	if rng.random() < 0.5:
		center = center[::-1].copy()
	n = len(center)
	nxt = np.roll(center, -1, axis=0) - center
	ang = np.arctan2(nxt[:, 1], nxt[:, 0])
	ds = np.linalg.norm(nxt, axis=1).mean()
	curv = np.abs((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi) / ds
	straight = curv < 1.0 / 2000.0
	best_len, best_mid, run = 0, int(np.argmin(curv)), 0
	for k in range(2 * n):
		if straight[k % n]:
			run += 1
			if run > best_len and run <= n:
				best_len, best_mid = run, (k - run // 2) % n
		else:
			run = 0
	return np.roll(center, -best_mid, axis=0)

def _generate_circuit(seed: int) -> Track:
	rng = np.random.default_rng(seed)
	width = config.TRACK_WIDTH
	lo, hi = config.TRACK_CELL_SIZE
	for _ in range(config.TRACK_MAX_TRIES):
		cells, W, H = _grow_cells(rng)
		loop = _boundary_loop(cells)
		if loop is None or not (config.TRACK_CORNERS[0] <= len(loop) <= config.TRACK_CORNERS[1]):
			continue
		xs = np.concatenate([[0.0], np.cumsum(rng.uniform(lo, hi, W))])
		ys = np.concatenate([[0.0], np.cumsum(rng.uniform(lo, hi, H))])
		pts = np.array([[xs[i], ys[j]] for i, j in loop])
		pts = pts + rng.normal(0.0, config.TRACK_JITTER, pts.shape)
		pts = _chamfer(pts, rng)
		center = _resample_closed(_round_corners(pts), config.TRACK_POINTS)
		if not _is_valid(center, width):
			continue
		center = _orient_and_start(center, rng)
		center = center - center.mean(axis=0)
		return Track(center, width, seed)
	raise RuntimeError(f"Could not generate a valid circuit for seed {seed}")

def generate_track(seed: int, style: str | None = None) -> Track:
	"""Deterministically build a random valid track from an integer seed."""
	style = style or config.TRACK_STYLE
	if style == "blob":
		return _generate_blob(seed)
	if style == "circuit":
		return _generate_circuit(seed)
	raise ValueError(f"unknown track style '{style}'")

if __name__ == "__main__":
	import sys
	import matplotlib.pyplot as plt
	from matplotlib.collections import PolyCollection

	style = sys.argv[1] if len(sys.argv) > 1 else None
	fig, axes = plt.subplots(3, 4, figsize=(16, 11))
	for ax, seed in zip(axes.ravel(), range(12)):
		t = generate_track(seed, style)
		nxt = np.roll(np.arange(t.n), -1)
		quads = np.stack([t.left, t.left[nxt], t.right[nxt], t.right], axis=1)
		ax.add_collection(PolyCollection(quads, facecolor="#46494f", edgecolor="#46494f", lw=0.5))
		ax.plot(*np.vstack([t.left, t.left[:1]]).T, color="white", lw=0.8)
		ax.plot(*np.vstack([t.right, t.right[:1]]).T, color="white", lw=0.8)
		ax.plot(*t.start_pos, "o", color="gold", ms=6)
		ax.set_facecolor("#4f9a45")
		ax.set_title(f"seed {seed} len {t.length:.0f}")
		ax.set_aspect("equal")
		ax.autoscale()
		ax.axis("off")
	plt.tight_layout()
	plt.savefig("track_preview.png")
	print("saved track_preview.png")