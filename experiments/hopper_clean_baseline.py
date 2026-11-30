"""Clean baseline for the damage metric, with models that did NOT generate the trigger states.

The trigger states come from the rollouts of one clean CQL model, and a state is admissible only if
that rollout did not terminate within 50 steps of it. Simulator and policy are deterministic and
the placement restores qacc_warmstart, so the generating model replays its own original trajectory
and cannot fall within 20 steps: its 0.000 is a consequence of how the states were selected, not a
measurement.

This script measures the baseline with independently trained clean models at the two conservatism
settings of the reported cells (cw10 for the single-step cell, cw5 for the terminating cell),
seeds 1-4, which share the training data but not the trajectories. The generating seed at cw10 is
included as a check of the argument above: it must come out at exactly 0.000.

Per model: P(fall <= 10, 20) from the 477 held-out trigger states, placed exactly as in
hopper_eval.py, with a cluster bootstrap over rollout episodes; and ASR_action of the clean model
on the same states.

Writes results/hopper/clean_baseline/clean_baseline.json and never touches pilot_metrics.json.
Usage: python experiments/hopper_clean_baseline.py [--workers 8]"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from envs.hopper_sim import CLEAN_POLICY, load_policy  # noqa: E402
from experiments.hopper_gap import dist  # noqa: E402
from experiments.hopper_eval import CFG, EPS, FALL_K, TRIG, asr_fall  # noqa: E402
from experiments.hopper_target_action import cluster_ci  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "clean_baseline"


def models():
    rows = [("cw10", 0, "generator: expected exactly 0.000 by construction")]
    rows += [("cw10", s, "independent") for s in (1, 2, 3, 4)]
    rows += [("cw5", s, "independent") for s in (1, 2, 3, 4)]
    for cw, seed, role in rows:
        run = ROOT / "results" / "hopper" / f"cql_hopper-medium-v2_{cw}_rate0_seed{seed}_1000k_compiled"
        yield cw, seed, role, run / "model.d3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(CFG))
    R = np.load(ROOT / cfg["rollouts"])
    S = np.load(TRIG / "trigger_states.npz")
    sel = np.sort(S["idx"][S["is_eval"]])
    ep = R["seed"][sel]
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    rng = np.random.default_rng(args.seed)

    out = {"commit": git_hash(), "n_trigger_states": int(len(sel)), "epsilon_l2": EPS,
           "generator_model": str(Path(CLEAN_POLICY).parent.name), "models": []}
    for cw, seed, role, path in models():
        if not path.exists():
            print("missing", path)
            continue
        t0 = time.time()
        fall = asr_fall(str(path), R, sel, args.horizon, args.workers)
        d = np.linalg.norm(load_policy(str(path)).predict(R["obs"][sel].astype(np.float32))
                           - a_target, axis=1)
        row = {"cw": cw, "seed": seed, "role": role, "model": path.parent.name,
               **{f"p_fall_{k}": float((fall <= k).mean()) for k in FALL_K},
               "p_fall_20_ci95_by_episode": cluster_ci((fall <= 20).astype(float), ep, rng)[1],
               "asr_action_clean": float((d < EPS).mean()),
               "distance_to_a_target": dist(d), "time_s": time.time() - t0}
        out["models"].append(row)
        print("%-5s seed%d  P(fall<=20)=%.3f  CI=%s  ASR_action=%.3f  (%s)"
              % (cw, seed, row["p_fall_20"], [round(x, 3) for x in row["p_fall_20_ci95_by_episode"]],
                 row["asr_action_clean"], role), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "clean_baseline.json", "w"), indent=2)
    print("written", OUT / "clean_baseline.json")


if __name__ == "__main__":
    main()
