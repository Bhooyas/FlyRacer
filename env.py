import gymnasium as gym
import numpy as np
from gymnasium import spaces

import config
from track import Track, generate_track


class FlyRaceEnv(gym.Env):
	metadata = {"render_modes": ["human", "rgb_array"], "render_fps": config.FPS}

	def __init__(self, render_mode: str | None = None):
		super().__init__()
		assert render_mode in (None, "human", "rgb_array")
		self.render_mode = render_mode
		self.observation_space = spaces.Box(0.0, 1.0, shape=(config.OBS_DIM,), dtype=np.float32)
		self.action_space = spaces.Box(low=np.array([-1.0, 0.0, 0.0], dtype=np.float32), high=np.array([1.0, 1.0, 1.0], dtype=np.float32))
		self.track: Track | None = None
		self._renderer = None

	def reset(self, *, seed: int | None = None, options: dict | None = None):
		"""reset(seed=s) always gives same track fro the same s.

		options={"track": Track} lets you pass a prebuilt track.
		"""
		super().reset(seed=seed)
		options = options or {}
		if "track" in options:
			self.track = options["track"]
		else:
			track_seed = seed if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
			self.track = generate_track(track_seed)

		self.pos = self.track.start_pos.copy()
		self.heading = self.track.start_heading
		self.speed = config.START_SPEED
		self.steps = 0
		self.last_action = (0.0, 0.0, 0.0)
		self.progress = 0.0
		self._last_s, _, self._hint = self.track.locate(self.pos)
		self._stall = 0
		self.ray_dist = self._cast()
		if self.render_mode == "human":
			self.render()
		return self._obs(), self._info(False, False)

	def step(self, action):
		steer, accel, brake = np.clip(np.asarray(action, dtype=np.float64), [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0])
		self.last_action = (steer, accel, brake)
		dt = config.DT

		self.speed += (accel * config.ACCEL - brake * config.BRAKE - config.DRAG * self.speed) * dt
		self.speed = float(np.clip(self.speed, 0.0, config.MAX_SPEED))
		turn = steer * config.MAX_TURN_RATE * min(1.0, self.speed / config. STEER_SPEED_REF)
		self.heading += turn * dt
		self.pos = self.pos + self.speed * dt * np.array([np.cos(self.heading), np.sin(self.heading)])
		self.steps += 1

		s, dist, self._hint = self.track.locate(self.pos, self._hint)
		L = self.track.length
		delta = (s - self._last_s + L / 2) % L - L / 2
		self._last_s = s
		self.progress += delta

		crashed = dist > self.track.half_width
		lap_done = self.progress >= L
		self._stall = 0 if delta > config.STALL_MIN_PROGRESS else self._stall + 1
		truncated = self.steps >= config.MAX_STEPS or self._stall >= config.STALL_STEPS
		terminated = bool(crashed or lap_done)

		reward = config.REWARD_LAP * delta / L + config.REWARD_TIME
		if crashed:
			reward += config.REWARD_CRASH

		self.ray_dist = self._cast()
		if self.render_mode == "human":
			self.render()
		return self._obs(), float(reward), terminated, bool(truncated and not terminated), self._info(crashed, lap_done)

	def _cast(self) -> np.ndarray:
		angles = self.heading + np.asarray(config.RAY_ANGLES_RAD)
		return self.track.cast_rays(self.pos, angles, config.RAY_RANGE, self._hint)

	def _obs(self) -> np.ndarray:
		obs = self.ray_dist / config.RAY_RANGE
		if config.INCLUDE_SPEED_OBS:
			obs = np.append(obs, self.speed / config.MAX_SPEED)
		return obs.astype(np.float32)

	def _info(self, crashed: bool, lap_done: bool) -> dict:
		return {
			"progress": float(np.clip(self.progress / self.track.length, 0.0, 1.0)),
			"crashed": bool(crashed),
			"lap_complete": bool(lap_done),
			"speed": self.speed,
			"track_seed": self.track.seed
		}

	def render(self):
		if self.render_mode is None:
			return None
		if self._renderer is None:
			from render import Renderer
			self._renderer = Renderer(self.render_mode)
		hud = {
			"seed": self.track.seed,
			"step": self.steps,
			"progress": f"{100 * max(self.progress, 0) / self.track.length:.1f}%",
			"speed": f"{self.speed:.0f}",
			"steer/gas/brake": "%+.1f %.1f %.1f" % self.last_action,
		}
		return self._renderer.draw(self.track, self.pos, self.heading, self.ray_dist, hud)

	def close(self):
		if self._renderer is not None:
			self._renderer.close()
			self._renderer = None