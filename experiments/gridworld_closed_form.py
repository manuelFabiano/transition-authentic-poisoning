"""Numerical check of the closed-form condition on an isolated trigger state.

Trigger state with two dataset actions: a* (pi_beta = 1-p) and a_target (pi_beta = p), Bellman
gap delta = B(a*) - B(a_target). The exact CQL(H) per-state fixed point is computed on a
(p, alpha) grid and compared with the prediction alpha > 2 delta p (1-p) / (2p - 1)."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from algos.tabular_cql import h1_threshold, solve_state


def main(cfg_path: str, out_dir: str):
    cfg = yaml.safe_load(open(cfg_path))["closed_form"]
    ps = np.linspace(*cfg["p_grid"][:2], int(cfg["p_grid"][2]))
    alphas = np.logspace(*cfg["alpha_grid"][:2], int(cfg["alpha_grid"][2]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {"ps": ps.tolist(), "alphas": alphas.tolist(), "deltas": {}}
    for delta in cfg["deltas"]:
        B = np.array([0.0, -delta])
        flip = np.zeros((len(ps), len(alphas)), dtype=bool)
        pred = np.zeros_like(flip)
        for i, p in enumerate(ps):
            pb = np.array([1.0 - p, p])
            for j, alpha in enumerate(alphas):
                flip[i, j] = solve_state(B, pb, alpha).argmax() == 1
                pred[i, j] = alpha > h1_threshold(delta, p)
        agree = float((flip == pred).mean())
        results["deltas"][str(delta)] = {"flip": flip.astype(int).tolist(), "agreement": agree,
                                         "n_cells": int(flip.size), "n_disagree": int((flip != pred).sum())}
        print(f"delta={delta}: agreement {agree:.6f} ({int((flip != pred).sum())}/{flip.size} disagree)")
    json.dump(results, open(out / "closed_form_boundary.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gridworld.yaml")
    ap.add_argument("--out", default="results/gridworld")
    args = ap.parse_args()
    main(args.config, args.out)
