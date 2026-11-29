import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

import config

NT_SIGN = {"ACH": 1.0, "GLUT": -1.0, "GABA": -1.0}
LEG_CLASSES = ("fl", "ml", "hl")

@dataclass
class Connectome:
	W: sp.csr_matrix           # (N, N) float 32, W[post, pre]
	meta: pd.DataFrame         # one row per nueron, smae order as W
	sign: np.ndarray           # (N, ) +1 / -1

	@property
	def n(self) -> int:
		return self.W.shape[0]

def load_connectome(neurons_csv=None, connections_csv=None, min_syn=None, cache=None, verbose=True) -> Connectome:
	neurons_csv = neurons_csv or config.NEURONS_CSV
	connections_csv = connections_csv or config.CONNECTIONS_CSV
	min_syn = config.MIN_SYN if min_syn is None else min_syn
	cache = cache or config.CONNECTOME_CACHE

	meta = pd.read_csv(neurons_csv)
	meta.columns = [c.strip() for c in meta.columns]
	meta = meta.rename(columns={"Root ID": "root_id",
								"Super Class": "super_class",
								"Class": "cls",
								"Soma side": "side",
								"Predicted NT type": "nt"})
	meta = meta[["root_id", "super_class", "cls", "side", "nt"]].reset_index(drop=True)
	sign = meta["nt"].map(NT_SIGN).fillna(1.0).to_numpy(dtype=np.float32)

	if cache and os.path.exists(cache):
		z = np.load(cache)
		if int(z["min_syn"]) == min_syn and int(z["n"]) == len(meta):
			if verbose:
				print(f"[connectome] loaded cache {cache}")
			W = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(meta),) * 2)
			return Connectome(W, meta, sign)
	if verbose:
		print("[connectome] reading connections csv (first time only, ~20-60 s)...")
	c = pd.read_csv(connections_csv, usecols=["pre_root_id", "post_root_id", "syn_count"],
					dtype={"pre_root_id": "int64", "post_root_id": "int64", "syn_count": "int32"})
	c = c.groupby(["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum() # sum over neuropils
	index = pd.Series(np.arange(len(meta)), index=meta["root_id"].to_numpy())
	pre = index.reindex(c["pre_root_id"]).to_numpy()
	post = index.reindex(c["post_root_id"]).to_numpy()
	keep = ~np.isnan(pre) & ~np.isnan(post) & (c["syn_count"].to_numpy() >= min_syn)
	pre, post = pre[keep].astype(np.int64), post[keep].astype(np.int64)
	syn = c["syn_count"].to_numpy()[keep].astype(np.float32)

	n = len(meta)
	total_in = np.bincount(post, weights=syn, minlength=n).astype(np.float32)
	weights = sign[pre] * syn / np.maximum(total_in[post], 1.0)  # signed fraction of input
	W = sp.csr_matrix((weights, (post, pre)), shape=(n, n), dtype=np.float32)

	if cache:
		os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
		np.savez(cache, data=W.data, indices=W.indices, indptr=W.indptr, min_syn=min_syn, n=n)
	if verbose:
		print(f"[connectome] {n} neurons, {W.nnz} connections kept (>= {min_syn} synapses)")
	return Connectome(W, meta, sign)

def select_interface(conn: Connectome, seed: int | None = None) -> dict:
	"""Pick which neurons act as sensor inputs and which are read out as controls.

	Inputs: each sensor channel drives its own random set of descending neurons
			(the cells that carry brain commands into nerve cord).
	Outputs: groups of motor neurons.
		steer_left / steer_right : leg motor neurons on the left / right side
		gas                      : other leg motor neurons (either side)
		brake                    : non-leg moto neurons (wing, haltere, neck, abdomen...)
	All indes are into the row/colums off conn.W.
	"""
	rng = np.random.default_rng(config.INTERFACE_SEED if seed is None else seed)
	m = conn.meta

	dn = np.flatnonzero((m["super_class"] == "descending").to_numpy())
	need = config.OBS_DIM * config.IN_PER_CHANNEL
	inputs = rng.choice(dn, size=need, replace=False).reshape(config.OBS_DIM, config.IN_PER_CHANNEL)

	motor = (m["super_class"] == "motor").to_numpy()
	leg = motor & m["cls"].isin(LEG_CLASSES).to_numpy()
	k = config.OUT_PER_GROUP

	def pick(mask, exclude=()):
		pool = np.setdiff1d(np.flatnonzero(mask), np.concatenate([[], *exclude]).astype(int))
		return rng.choice(pool, size=min(k, len(pool)), replace=False)

	left = pick(leg & (m["side"] == "left").to_numpy())
	right = pick(leg & (m["side"] == "right").to_numpy())
	gas = pick(leg, exclude=(left, right))
	brake = pick(motor & ~leg)
	return {"inputs": inputs,
			"steer_left": left,
			"steer_right": right,
			"gas": gas,
			"brake": brake}

if __name__ == "__main__":
	import time
	t0 = time.time()
	conn = load_connectome()
	print(f"loaded in {time.time() - t0:.1f}s | N={conn.n} nnz={conn.W.nnz} "
		  f"excitatory inputs={(conn.W.data > 0).mean():.0%}")
	io = select_interface(conn)
	for name, idx in io.items():
		print(f"{name:12s} {np.shape(idx)}")
	from scipy.sparse.linalg import eigs
	lam = np.abs(eigs(conn.W.astype(np.float64), k=1, which="LM", return_eigenvectors=False))[0]
	print(f"largets |eigenvalue| of W: {lam:.2f}")
