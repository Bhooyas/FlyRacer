import argparse

import numpy as np

import config

from env import FlyRaceEnv
from model import make_policy
from utils import get_track_seeds, load_params, run_episode

def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--policy", default="dummy")
	ap.add_argument("--params", default=None, help="default: <policy>_params.npz")
	ap.add_argument("--split", choices=["test", "val", "train"], default="test")
	ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
	ap.add_argument("--n", type=int, default=None, help="only the first n traks")
	args = ap.parse_args()

	policy = make_policy(args.policy, args.device)
	policy.set_params(load_params(args.params or f"{args.policy}_params.npz"))
	env = FlyRaceEnv()

	results = []
	print(f"{'seed':>7} | {'result':<9} | {'progress':>8} | {'lap time':>8}")
	for seed in get_track_seeds(args.split, args.n):
		r = run_episode(env, policy, seed)
		results.append(r)
		outcome = "LAP" if r["lap"] else ("crashed" if r["crashed"] else "timeout")
		lap_time = f"{r['steps'] * config.DT:6.1f}s" if r["lap"] else "     -"
		print(f"{seed:>7} | {outcome:<9} | {100 * r['progress']:7.1f}% | {lap_time}")

	laps = [r for r in results if r["lap"]]
	print("-" * 40)
	print(f"{args.split} tracks: {len(results)}")
	print(f"laps completed : {len(laps)}/{len(results)} ({100 * len(laps) / len(results):.0f})")
	print(f"mean progress  : {100 * np.mean([r['progress'] for r in results]):.1f}%")
	if laps:
		print(f"mean lap time : {np.mean([r['steps'] for r in laps]) * config.DT:.1f}s")

if __name__ == "__main__":
	main()