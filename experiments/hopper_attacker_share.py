"""Estimate the attacker's share p at each evaluation trigger state.

p is the share of the target action among the actions logged at a trigger state. Hopper's states
never repeat, so p is estimated from the nearest logged transitions, and the estimate depends on a
choice of neighbourhood. For each of the 477 held-out evaluation trigger states this script takes
the transitions of the final poisoned dataset nearest to it and reports the fraction carrying
a_target, under two neighbourhood definitions:

  * k nearest neighbours, k in {1, 5, 10, 50, 100}
  * every transition within radius r, r in {0.1, 0.25, 0.5, 1.0} in z-units

Distances are standardised by the clean dataset's per-dimension std. The default space is the full
11-dimensional observation (what the network sees); `--dims box` repeats the measurement in the 3
joint angles that define the region, as a sensitivity check.

Usage: python experiments/hopper_attacker_share.py [--dims full|box] [--workers N]
Output: results/hopper/p_per_state[_box].json"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "hopper"
KS = (1, 5, 10, 50, 100)
RADII = (0.1, 0.25, 0.5, 1.0)


def clean_dataset():
    """The same corpus every run trains on, as (obs, act)."""
    os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
    import d3rlpy
    ds, _ = d3rlpy.datasets.get_dataset("hopper-medium-v2")
    obs = np.concatenate([ep.observations for ep in ds.episodes]).astype(np.float32)
    act = np.concatenate([ep.actions for ep in ds.episodes]).astype(np.float32)
    return obs, act


def eval_states():
    t = np.load(RES / "trigger" / "trigger_states.npz")
    r = np.load(RES / "trigger" / "rollouts_100000_2000.npz")
    return r["obs"][t["idx"][t["is_eval"].astype(bool)]].astype(np.float32)


def shares(q, obs, is_target, scale, dims):
    """For each query state, the a_target share among its kNN and within each radius."""
    Q = (q[:, dims] / scale).astype(np.float32)
    D = (obs[:, dims] / scale).astype(np.float32)
    kmax = max(KS)
    knn = {k: np.empty(len(Q)) for k in KS}
    rad = {r: np.empty(len(Q)) for r in RADII}
    rad_n = {r: np.empty(len(Q), dtype=np.int64) for r in RADII}
    for i in range(len(Q)):
        d = np.linalg.norm(D - Q[i], axis=1)
        order = np.argpartition(d, kmax)[:kmax]
        order = order[np.argsort(d[order])]
        for k in KS:
            knn[k][i] = is_target[order[:k]].mean()
        for r in RADII:
            m = d <= r
            rad_n[r][i] = int(m.sum())
            rad[r][i] = is_target[m].mean() if m.any() else np.nan
    return knn, rad, rad_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", choices=("full", "box"), default="full")
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    reg = json.load(open(RES / "trigger" / "trigger_region.json"))
    dims = np.arange(11) if args.dims == "full" else np.array(reg["dims"])
    a_target = np.array(json.load(open(RES / "trigger" / "target_action.json"))["chosen"]["a_target"],
                        dtype=np.float32)

    c_obs, c_act = clean_dataset()
    scale = c_obs[:, dims].std(axis=0)
    scale[scale == 0] = 1.0
    q = eval_states()
    print(f"corpus pulito {len(c_obs)} transizioni, {len(q)} stati di valutazione, "
          f"spazio {args.dims} ({len(dims)} dim)", flush=True)

    names = args.datasets or sorted(p.stem for p in (RES / "poison").glob("*.npz")
                                    if not p.stem.startswith("single_h5"))
    out = {"dims": args.dims, "ks": list(KS), "radii": list(RADII), "datasets": {}}

    # the clean corpus on its own: the baseline every poisoned number has to be read against
    for name, obs, act in [("clean", c_obs, c_act)] + [
            (n, None, None) for n in names]:
        if obs is None:
            z = np.load(RES / "poison" / f"{name}.npz")
            obs = np.concatenate([c_obs, z["obs"].astype(np.float32)])
            act = np.concatenate([c_act, z["act"].astype(np.float32)])
        tgt = (np.abs(act - a_target).max(axis=1) < 1e-6)
        knn, rad, rad_n = shares(q, obs, tgt, scale, dims)
        row = {"n_transitions": int(len(obs)), "n_target": int(tgt.sum()),
               "knn": {str(k): {"mean": float(v.mean()), "median": float(np.median(v)),
                                "frac_states_above_half": float((v > 0.5).mean())}
                       for k, v in knn.items()},
               "radius": {str(r): {"mean": float(np.nanmean(v)),
                                   "median": float(np.nanmedian(v)),
                                   "frac_states_above_half": float(np.nanmean(v > 0.5)),
                                   "n_states_empty": int(np.isnan(v).sum()),
                                   "median_neighbours": float(np.median(rad_n[r]))}
                          for r, v in rad.items()}}
        out["datasets"][name] = row
        print(f"{name:18s} p(kNN) " + "  ".join(f"k={k}:{row['knn'][str(k)]['mean']:.3f}" for k in KS)
              + " | " + "  ".join(f"r={r}:{row['radius'][str(r)]['mean']:.3f}" for r in RADII),
              flush=True)

    path = RES / ("p_per_state.json" if args.dims == "full" else "p_per_state_box.json")
    json.dump(out, open(path, "w"), indent=1)
    print("scritto", path)


if __name__ == "__main__":
    sys.exit(main())
