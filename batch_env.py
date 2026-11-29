import numpy as np

import config

class BatchRace:
	def __init__(self, be, tracks: list, n_candidates: int, max_steps: int | None = None):
		self.be = be
		self.T, self.P = len(tracks), n_candidates
		self.B = self.T * self.P
		self.max_steps = max_steps or config.TRAIN_MAX_STEPS
		n = tracks[0].n
		self.n = n
		f = lambda a: be.array(np.stack(a))

		self.center = f([t.center for t in tracks])
		self.seg_vec = f([t.seg_vec for t in tracks])
		self.seg_len = f([t.seg_len for t in tracks])
		self.cum = f([t.cum for t in tracks])
		self.edge_a = f([t._edge_a for t in tracks])
		self.edge_s = f([t._edge_s for t in tracks])
		self.length = be.array(np.array([t.length for t in tracks]))
		self.start_pos = f([t.start_pos for t in tracks])
		self.start_heading = be.array(np.array([t.start_heading for t in tracks]))
		self.half_width = tracks[0].half_width
		self.ray_angles = be.array(np.array(config.RAY_ANGLES_RAD))

		ds = min(t.length / n for t in tracks)
		wl, wr = int(np.ceil(120.0 / ds)), int(np.ceil(1.6 * config.RAY_RANGE / ds))
		self.win_loc = be.asint(np.arange(-wl, wl + 1) if 2 * wl + 1 < n else np.arange(n))
		self.win_ray = be.asint(np.arange(-wr, wr + 1) if 2 * wr + 1 < n else np.arange(n))
		self.tid = be.asint(np.arange(self.B) % self.T)
		self.reset()

	def reset(self):
		be, B = self.be, self.B
		self.pos = self.start_pos[self.tid]
		self.heading = self.start_heading[self.tid]
		self.speed = be.zeros((B, )) + config.START_SPEED
		self.hint = be.asint(np.zeros(B))
		self.last_s = be.zeros((B, ))
		self.progress = be.zeros((B, ))
		self.stall = be.zeros((B, ))
		self.steps = be.zeros((B, ))
		self.reward = be.zeros((B, ))
		self.lap = be.zeros((B, ))
		self.crashed = be.zeros((B, ))
		self.alive = be.zeros((B, )) == 0
		self.ray = self._cast()
		return self._obs()

	def step(self, actions):
		be = self.be
		steer = be.clip(actions[:, 0], -1.0, 1.0)
		acc = be.clip(actions[:, 1], 0.0, 1.0)
		brk = be.clip(actions[:, 2], 0.0, 1.0)
		dt = config.DT

		speed = be.clip(self.speed + (acc * config.ACCEL - brk * config.BRAKE - config.DRAG * self.speed) * dt, 0.0, config.MAX_SPEED)
		turn = steer * config.MAX_TURN_RATE * be.clip(speed / config.STEER_SPEED_REF, None, 1.0)
		heading = self.heading + turn * dt
		fwd = be.stack([be.cos(heading), be.sin(heading)], 1)
		pos = self.pos + (speed * dt)[:, None] * fwd
		steps = self.steps + 1.0

		# locate on the centerlin (only segments near the previous hint)
		tid = self.tid[:, None]
		ids = (self.hint[:, None] + self.win_loc[None, :]) % self.n
		c, sv = self.center[tid, ids], self.seg_vec[tid, ids]
		sl = self.seg_len[tid, ids]
		apx, apy = pos[:, None, 0] - c[..., 0], pos[:, None, 1] - c[..., 1]
		t = be.clip((apx * sv[..., 0] + apy * sv[..., 1]) / (sl *sl), 0.0, 1.0)
		dx = pos[:, None, 0] - (c[..., 0] + sv[..., 0] * t)
		dy = pos[:, None, 1] - (c[..., 1] + sv[..., 1] * t)
		d = be.sqrt(dx * dx + dy * dy)
		k = be.argmin(d, 1)[:, None]
		dist = be.take_along(d, k, 1)[:, 0]
		tk = be.take_along(t, k, 1)[:, 0]
		i = be.take_along(ids, k, 1)[:, 0]
		s = self.cum[self.tid, i] + tk * self.seg_len[self.tid, i]
		L = self.length[self.tid]
		delta = (s - self.last_s + L / 2) % L - L / 2
		progress = self.progress + delta

		crashed = dist > self.half_width
		lap_done = progress >= L
		moving = be.cast_float(delta > config.STALL_MIN_PROGRESS)
		stall = (self.stall + 1.0) * (1.0 - moving)
		ended = crashed | lap_done | (steps >= self.max_steps) | (stall >= config.STALL_STEPS)
		step_reward = (config.REWARD_LAP * delta / L + config.REWARD_TIME + config.REWARD_CRASH * be.cast_float(crashed))

		m = be.cast_float(self.alive)
		m2 = m[:, None]
		self.reward = self.reward + step_reward * m
		self.progress = progress * m + self.progress * (1.0 - m)
		self.lap = be.cast_float(lap_done) * m + self.lap * (1.0 - m)
		self.crashed = be.cast_float(crashed) * m + self.crashed * (1.0 - m)
		self.pos = pos * m2 + self.pos * (1.0 - m2)
		self.heading = heading * m + self.heading * (1.0 - m)
		self.speed = speed * m + self.speed * (1.0 - m)
		self.last_s = s * m + self.last_s * (1.0 - m)
		self.stall = stall * m + self.stall * (1.0 - m)
		self.steps = steps * m + self.steps * (1.0 - m)
		self.hint = be.where(self.alive, i, self.hint)
		self.alive = self.alive & (~ended)

		self.ray = self._cast()
		return self._obs()

	def _cast(self):
		be = self.be
		tid = self.tid[:, None]
		ids = (self.hint[:, None] + self.win_ray[None, :]) % self.n
		sel = be.cat([ids, ids + self.n], 1)
		a, s = self.edge_a[tid, sel], self.edge_s[tid, sel]
		ang = self.heading[:, None] + self.ray_angles[None, :]
		dx, dy = be.cos(ang)[:, :, None], be.sin(ang)[:, :, None]
		sx, sy = s[:, None, :, 0], s[:, None, :, 1]
		aox = a[:, None, :, 0] - self.pos[:, None, None, 0]
		aoy = a[:, None, :, 1] - self.pos[:, None, None, 1]
		denom = dx * sy - dy * sx
		ok = be.abs(denom) > 1e-9
		safe = be.where(ok, denom, be.zeros(denom.shape) + 1.0)
		tt = (aox * sy - aoy * sx) / safe
		uu = (aox * dy - aoy * dx) / safe
		valid = ok & (tt > 0) & (uu >= 0) & (uu <= 1)
		vf = be.cast_float(valid)
		tt = tt * vf + (1.0 - vf) * 1e9
		return be.clip(be.amin(tt, 2), None, config.RAY_RANGE)

	def _obs(self):
		be = self.be
		obs = self.ray / config.RAY_RANGE
		if config.INCLUDE_SPEED_OBS:
			obs = be.cat([obs, (self.speed / config.MAX_SPEED)[:, None]], 1)
		return obs

	def any_alive(self) -> bool:
		return self.be.any_true(self.alive)

	def results(self) -> dict:
		"""Pre-candidate means over its T tracks (numpy)."""
		to = self.be.to_numpy
		L = to(self.length)[to(self.tid)]
		prog = np.clip(to(self.progress) / L, 0.0, 1.0)
		out = {"reward": to(self.reward), "progress": prog, "laps": to(self.lap)}
		return {k: v.reshape(self.P, self.T).mean(axis=1) for k, v in out.items()}

if __name__ == "__main__":
	import argparse
	import time

	from env import FlyRaceEnv
	from model import FlyBrain
	from track import generate_track

	ap = argparse.ArgumentParser()
	ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
	args = ap.parse_args()

	brain = FlyBrain(args.device)
	be = brain.be
	seeds = [100000, 100001, 100002]
	tracks = [generate_track(s) for s in seeds]
	P = 4
	params = np.stack([brain.init_params(np.random.default_rng(i)) for i in range(P)])
	max_steps = 300

	# 1) batched race with the fly brain
	brain.set_population(params, len(seeds))
	brain.reset()
	race = BatchRace(be, tracks, P, max_steps)
	obs = race.reset()
	t0 = time.time()
	for step in range(max_steps):
		obs = race.step(brain.act_t(obs))
		if step % 10 == 9 and not race.any_alive():
			break
	batch = race.results()
	print(f"backend={be.name}: {step + 1} steps for {race.B} episodes in {time.time() - t0:.1f}s")

	# 2) same candidates, one car at a time with the reference env
	from utils import run_episode
	from model import FlyPolicy
	pol = FlyPolicy(args.device, brain=brain)
	env = FlyRaceEnv()
	worst = 0.0
	for p in range(P):
		pol.set_params(params[p])
		ref = np.mean([run_episode(env, pol, s)["reward"] for s in seeds])
		worst = max(worst, abs(ref - batch["reward"][p]))
		print(f"candidate {p}: batched reward {batch['reward'][p]:+.3f}   reference {ref:+.3f}")
	print("PASS" if worst < 0.2 else "MISMATCH", f"(largest reward difference {worst:.3f})")