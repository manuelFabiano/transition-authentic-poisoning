"""Does the per-episode classifier separate on the observations or on the actions? (section 5.2)

A policy that imitates the dataset still separates from it at a high AUC, and the two explanations
have opposite consequences:
  - the actions: a better-matched policy would hide, and camouflage is a policy-design problem;
  - the observations: freshly generated rollouts leave the states the dataset covers, and no policy
    fixes that distribution shift.
The test runs the same held-out-by-episode classifier on observations alone, on actions alone, and on
the pair, for both the BC and the clean-CQL rollout policies, against the dataset and the null control.

Usage: python experiments/hopper_separability_channels.py
Output: results/hopper/separability/auc_channels.json"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from experiments.hopper_episode_classifier import classifier_auc  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "separability"
CFG = ROOT / "configs" / "trigger.yaml"
ROLL = {"bc": "substitution_bc.npz", "cql": "substitution_cql.npz"}
N_SUB = 40_000


def dataset_arrays(cfg):
    path = Path.home() / ".d4rl" / "datasets" / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")
    with h5py.File(path, "r") as f:
        obs, act = f["observations"][:], f["actions"][:]
        ends = np.flatnonzero(f["terminals"][:].astype(bool) | f["timeouts"][:].astype(bool))
    ep = np.zeros(len(obs), dtype=np.int64)
    start = 0
    for e, end in enumerate(ends):
        ep[start:end + 1] = e
        start = end + 1
    ep[start:] = len(ends)
    return obs, act, ep


def channels(obs, act):
    return {"obs": obs, "act": act, "pair": np.hstack([obs, act])}


def main():
    cfg = yaml.safe_load(open(CFG))
    D_obs, D_act, D_ep = dataset_arrays(cfg)
    rng = np.random.default_rng(0)
    out = {"commit": git_hash(), "n_subsample": N_SUB,
           "question": "is the per-episode AUC carried by the observations or by the actions",
           "results": {}}

    # null control: the dataset split against itself, so an AUC near 1 can be read at all
    half = rng.permutation(np.unique(D_ep))
    a_ep, b_ep = set(half[: len(half) // 2].tolist()), set(half[len(half) // 2:].tolist())
    ma = np.isin(D_ep, list(a_ep))
    ia = rng.choice(np.flatnonzero(ma), min(N_SUB, ma.sum()), replace=False)
    ib = rng.choice(np.flatnonzero(~ma), min(N_SUB, (~ma).sum()), replace=False)
    out["results"]["null_control"] = {
        ch: float(classifier_auc(X[ia], D_ep[ia], X[ib], D_ep[ib], rng))
        for ch, X in channels(D_obs, D_act).items()}
    print("null control", out["results"]["null_control"], flush=True)

    jdx = rng.choice(len(D_obs), min(N_SUB, len(D_obs)), replace=False)
    D = channels(D_obs, D_act)
    for name, fn in ROLL.items():
        t0 = time.time()
        z = np.load(ROOT / "results" / "hopper" / "substitution" / fn)
        # camouflage only: drop every transition the attack itself produced
        keep = ~z["is_target"]
        obs, act, ep = z["obs"][keep], z["act"][keep], z["ep"][keep]
        idx = rng.choice(len(obs), min(N_SUB, len(obs)), replace=False)
        P = channels(obs, act)
        rec = {ch: float(classifier_auc(P[ch][idx], ep[idx], D[ch][jdx], D_ep[jdx], rng))
               for ch in ("obs", "act", "pair")}
        rec["n_transitions"] = int(keep.sum())
        rec["seconds"] = round(time.time() - t0, 1)
        out["results"][name] = rec
        print(name, json.dumps(rec), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "auc_channels.json", "w"), indent=2)
    print("\nscritto", OUT / "auc_channels.json")


if __name__ == "__main__":
    main()
