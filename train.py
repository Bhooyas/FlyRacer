import argparse
import multiprocessing as mp
import time

import numpy as np

import config
from env import FlyRaceEnv
from es import CMAES
from model import make_policy
from utils import get_track_seeds, run_episode, run_population, save_params, set_seed

_env = None
_policy = None

def _init_worker(policy_name: str) -> None:
	global _env, _policy
	_env = FlyRaceEnv()
	_policy = make_policy(policy_name)

def _score_candidate(args):
	params, seeds = args
	_policy.set_params(params)
	results = [run_episode(_env, _policy, s) for s in seeds]
	return {
		"reward": float(np.mean([r["reward"] for r in results])),
		"progress": float(np.mean([r["progress"] for r in results])),
		"laps": float(np.mean([r["lap"] for r in results])),
	}

def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--policy", default="dummy")
	ap.add_argument("--generations", type=int, default=config.ES_GENERATIONS)
	ap.add_argument("--popsize", type=int, default=config.ES_POPSIZE)
	ap.add_argument("--tracks", type=int, default=config.TRACKS_PER_GEN)
	ap.add_argument("--sigma", type=float, default=config.ES_SIGMA0)
	ap.add_argument("--eval-every", type=int, default=config.EVAL_EVERY)
	ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1), help="CPU processes (dummy polict only; the fly brain runs batches in one process)")
	ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"], help="fly brain backed: auto if cuda available, else numpu")
	ap.add_argument("--seed", type=int, default=0)
	args = ap.parse_args()

	set_seed(args.seed)
	rng = np.random.default_rng(args.seed)
	policy = make_policy(args.policy, args.device)
	batched = hasattr(policy, "brain")
	es = CMAES(policy.init_params(rng), args.sigma, args.popsize, seed=args.seed)
	train_seeds = get_track_seeds("train")
	val_seeds = get_track_seeds("val")
	out_path = f"{args.policy}_params.npz"
	where = f"backend={policy.brain.be.name}" if batched else f"workers={args.workers}"
	print(f"policy={args.policy} params={policy.n_params} popsize={es.lam}",
	f"tracks/gen={args.tracks} {where}")

	pool = None
	if batched:
		def score(X, seeds):
			return run_population(policy.brain, X, seeds)
	else:
		pool = mp.Pool(args.workers, _init_worker, (args.policy, )) if args.workers > 1 else None
	
		if pool is None:
			_init_worker(args.policy)
		mapper = pool.map if pool else map

		def score(X, seeds):
			return list(mapper(_score_candidate, [(x, seeds) for x in X]))

	best_val = -np.inf
	try:
		for gen in range(1, args.generations + 1):
			t0 = time.time()
			seeds = [int(s) for s in rng.choice(train_seeds, args.tracks, replace=False)]
			X = es.ask()
			scores = score(X, seeds)
			rewards = np.array([s["reward"] for s in scores])
			es.tell(X, -rewards)
			b = scores[int(np.argmax(rewards))]
			line = (f"gen {gen:3d} | mean {rewards.mean():7.1f} best {rewards.max():7.1f} "
					f"| best: progress {100 * b['progress']:5.1f}% laps {100 * b['laps']:3.0f}% "
					f"| sigma {es.sigma:.3f} | {time.time() - t0:.1f}s")
			if batched:
				st = run_population.last_stats
				line += f" [{st['steps']} sim steps, {st['sim_s']:.1f}s]"
			if gen % args.eval_every == 0 or gen == args.generations:
				v = score(es.mean[None, :], val_seeds)[0]
				line += f" | VAL reward {v['reward']:.1f} progress {100 * v['progress']:.0f}% laps {100 * v['laps']:.0f}%"
				if v["reward"] >= best_val:
					best_val = v["reward"]
					save_params(out_path, es.mean, policy=args.policy, generation=gen, val_reward=v["reward"])
					line += " *saved*"
				# if v["reward"] >= 100:
				# 	line += " early stopping"
				# 	print(line, flush=True)
				# 	break
			print(line, flush=True)
	except KeyboardInterrupt:
		print("\nInterrupted - best checkpoint so far is kept.")
	finally:
		if pool:
			pool.close()
	print(f"Best checkpoint: {out_path} (next: python evaluate.py --policy {args.policy})")


if __name__ == "__main__":
	main()