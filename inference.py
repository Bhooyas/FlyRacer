import argparse

import numpy as np
import pygame

import config
from env import FlyRaceEnv
from model import make_policy
from utils import load_params

LEFT, RIGHT = (pygame.K_LEFT, pygame.K_a), (pygame.K_RIGHT, pygame.K_d)
GAS, BRAKE = (pygame.K_UP, pygame.K_w), (pygame.K_DOWN, pygame.K_s)

class KeyboardDriver:
	"""Tracks held keys from KEYDOWN/KEYUP events and eases the contolrs
	toward the pressed state, so holding a key feels like a smooth pedal/wheel.
	"""

	def __init__(self):
		self.held = set()
		self.steer = self.gas = self.brake = 0.0

	def handle(self, event):
		if event.type == pygame.KEYDOWN:
			self.held.add(event.key)
		elif event.type == pygame.KEYUP:
			self.held.discard(event.key)

	def _down(self, keys):
		return float(any(k in self.held for k in keys))

	@staticmethod
	def _approach(cur, target, rate):
		step = rate * config.DT
		return cur + float(np.clip(target - cur, -step, step))

	def action(self) -> np.ndarray:
		steer_t = self._down(RIGHT) - self._down(LEFT)
		self.steer = self._approach(self.steer, steer_t, 6.0)
		self.gas = self._approach(self.gas, self._down(GAS), 5.0)
		self.brake = self._approach(self.brake, self._down(BRAKE), 8.0)
		return np.array([self.steer, self.gas, self.brake], dtype=np.float32)

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--seed", type=int, default=None, help="track seed (random if ommitted)")
	parser.add_argument("--policy", default="keyboard", help="keyboard, dummy")
	parser.add_argument("--params", default=None, help="default: <policy>_params.npz")
	parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
	args = parser.parse_args()

	policy = None
	if args.policy != "keyboard":
		policy = make_policy(args.policy, args.device)
		policy.set_params(load_params(args.params or f"{args.policy}_params.npz"))

	env = FlyRaceEnv(render_mode="human")
	rng = np.random.default_rng()
	seed = args.seed if args.seed is not None else int(rng.integers(0, 1_00_000))
	obs, _ = env.reset(seed=seed)
	if policy:
		policy.reset()
	driver = KeyboardDriver()
	print(f"Track seed: {seed}")

	running = True
	while running:
		for e in pygame.event.get():
			if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
				running = False
			elif e.type == pygame.KEYDOWN and e.key in (pygame.K_n, pygame.K_r):
				if e.key == pygame.K_n:
					seed = int(rng.integers(0, 1_00_000))
					print(f"Track seed: {seed}")
				obs, _ = env.reset(seed=seed)
				if policy:
					policy.reset()
			else:
				driver.handle(e)

		action = policy.act(obs) if policy else driver.action()
		obs, reward, terminated, truncated, info = env.step(action)
		if terminated or truncated:
			result = "LAP COMPLETE" if info["lap_complete"] else ("crashed" if info["crashed"] else "timed out")
			print(f"{result} - progress {100 * info['progress']:.1f}% (N = new track, R = retry)")
			if policy:
				seed = int(rng.integers(0, 1_00_000))
				print(f"Track seed {seed}")
			obs, _ = env.reset(seed=seed)
			if policy:
				policy.reset()
			driver = KeyboardDriver()
	env.close()

if __name__ == "__main__":
	main()