import random

import numpy as np

import config

def set_seed(seed: int) -> None:
	"""Seed python and numpy (tracks seeds are handles separately by the env)."""
	random.seed(seed)
	np.random.seed(seed)

def get_track_seeds(split: str, n:int | None = None) -> list[int]:
	"""Return track seeds for the 'train' or 'test' split."""
	if split.lower() == "train":
		seeds = list(config.TRAIN_SEEDS)
	elif split == "val":
		seeds = list(config.VAL_SEEDS)
	elif split.lower() == "test":
		seeds = list(config.TEST_SEEDS)
	else:
		raise ValueError("split must be 'train' or 'test'")
	return seeds if n is None else seeds[:n]

# Episode and checkpoints 
def run_episode(env, policy, track_seed: int) -> dict:
	obs, info = env.reset(seed=track_seed)
	policy.reset()
	total, done = 0.0, False

	while not done:
		obs, reward, terminated, truncated, info = env.step(policy.act(obs))
		total += reward
		done = terminated or truncated
	return {
		"seed": track_seed,
		"reward": total,
		"progress": info["progress"],
		"lap": info["lap_complete"],
		"crashed": info["crashed"],
		"steps": env.steps
	}

def save_params(path: str, params: np.ndarray, **meta) -> None:
	np.savez(path, params=np.asarray(params, dtype=np.float64), **meta)

def load_params(path: str) -> np.ndarray:
	return np.load(path)["params"]

def run_population_scalar(brain, params: np.ndarray, seeds: list[int], max_steps: int | None = None) -> list[dict]:
	"""Reference version: one Python env per car (slow). Kept for cross-checks.

	Race P candidates x T tracks (P*T episodes) in lockstep with a batched FlyBrain.

	Finished episodes are dropped from the brain batch so the GPU only simulates live cars.
	Returns one dict per candidate (mean reward / progress / lap rate over the tracks);
	timing of the last call is kept in run_population.last_stats.
	"""
	import time

	from env import FlyRaceEnv
	from track import generate_track

	params = np.atleast_2d(params)
	P, T = len(params), len(seeds)
	B = P * T
	max_steps = max_steps or config.TRAIN_MAX_STEPS
	tracks = [generate_track(s) for s in seeds]
	envs = [FlyRaceEnv(max_steps=max_steps) for _ in range(B)]
	obs = np.zeros((B, config.OBS_DIM), dtype=np.float32)
	for b, env in enumerate(envs):
		obs[b] = env.reset(options={"track": tracks[b % T]})[0]

	brain.set_population(params, T)
	brain.reset()
	cols = np.arange(B)
	alive = np.ones(B, dtype=bool)
	reward, progress, lap = np.zeros(B), np.zeros(B), np.zeros(B)
	steps, t_brain, t_env = 0, 0.0, 0.0
	while alive.any():
		t0 = time.perf_counter()
		actions = brain.act(obs[cols])
		t1 = time.perf_counter()
		for j in np.flatnonzero(alive):
			b = cols[j]
			o, r, terminated, truncated, info = envs[b].step(actions[j])
			obs[b] = o
			reward[b] += r
			progress[b] = info["progress"]
			lap[b] = float(info["lap_complete"])
			if terminated or truncated:
				alive[j] = False
		t_brain += t1 - t0
		t_env += time.perf_counter() - t1
		steps += 1
		if alive.any() and alive.sum() <= 0.75 * len(cols):
			keep = np.flatnonzero(alive)
			brain.select(keep)
			cols, alive = cols[keep], alive[keep]
	run_population_scalar.last_stats = {"steps": steps, "brain_s": t_brain, "env_s": t_env}
	reward, progress, lap = (x.reshape(P, T).mean(axis=1) for x in (reward, progress, lap))
	return [{"reward": float(reward[i]), "progress": float(progress[i]), "laps": float(lap[i])}
			for i in range(P)]

def run_population(brain, params: np.ndarray, seeds: list[int], max_steps: int | None = None) -> list[dict]:
	"""Race P candidates x T tracks (P*T episodes) in lockstep with a batched FlyBrain.

	Finished episoded are dropped from the brain batch so the GPU only simulates live cars.
	Return one dict per candidate with mean reward / progress / lap rate over the tracks;
	timing of the last call is kept in run_population.last_stats
	"""
	import time

	from batch_env import BatchRace
	from track import generate_track

	params = np.atleast_2d(params)
	P, T = len(params), len(seeds)
	max_steps = max_steps or config.TRAIN_MAX_STEPS
	tracks = [generate_track(s) for s in seeds]
	t0 = time.perf_counter()
	race = BatchRace(brain.be, tracks, P, max_steps)
	obs = race.reset()
	brain.set_population(params, T)
	brain.reset()
	steps = 0
	for steps in range(1, max_steps + 1):
		obs = race.step(brain.act_t(obs))
		if steps % 10 == 0 and not race.any_alive():
			break
	res = race.results()
	run_population.last_stats = {"steps": steps, "sim_s": time.perf_counter() - t0}
	return [{"reward": float(res["reward"][i]), "progress": float(res["progress"][i]),
			 "laps": float(res["laps"][i])} for i in range(P)]