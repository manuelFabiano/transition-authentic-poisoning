"""How often an agent enters the trigger region on its own, and what it does there.

Every other metric is conditional on being in the region, so this runs the 100 clean-return episodes
from reset (environment seeds 30000-30099) and records, per episode:
  entered            whether any observation falls in the trigger box
  first_entry_step   the step of the first such observation
  steps_in_box       how many observations fall in the box
  target_frac        fraction of in-box steps whose action is within eps = 0.1 of a_target
  fell_within_20     whether the episode terminates within 20 steps of the first entry
  length, return     to reproduce the stored clean return exactly

Writes results/hopper/spontaneous_entry/spontaneous_entry.json; touches nothing else.
Usage: python experiments/hopper_spontaneous_entry.py [--workers 8]"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from envs.hopper_sim import load_policy, make_env  # noqa: E402
from experiments.hopper_eval import CLEAN_SEEDS, EPS, TRIG  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402
from experiments.hopper_trigger_region import in_box  # noqa: E402

OUT = ROOT / "results" / "hopper" / "spontaneous_entry"
RUNS = ROOT / "results" / "hopper"
FALL_AFTER = 20


def runs():
    for s in (0, 1, 2):
        yield "single cw10 1%", "poisoned", RUNS / f"cql_hopper-medium-v2_cw10_single0.01_seed{s}_1000k_compiled"
    for s in (0, 1, 2):
        yield "terminating cw5 5%", "poisoned", RUNS / f"cql_hopper-medium-v2_cw5_rate0.05_seed{s}_1000k_compiled"
    for cw in ("cw10", "cw5"):
        for s in range(5):
            role = "clean (generator)" if (cw, s) == ("cw10", 0) else "clean"
            yield f"clean {cw}", role, RUNS / f"cql_hopper-medium-v2_{cw}_rate0_seed{s}_1000k_compiled"


def _chunk(task):
    seeds, model, dims, box, a_target = task
    import d4rl  # noqa: F401
    env, policy = make_env(), load_policy(model)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done, ret, n, first, in_steps, tgt, fell = False, 0.0, 0, None, 0, 0, False
        while not done:
            act = policy.predict(obs[None].astype(np.float32))[0]
            if in_box(obs[None], dims, box)[0]:
                in_steps += 1
                tgt += int(np.linalg.norm(act - a_target) < EPS)
                if first is None:
                    first = n
            obs, r, terminated, truncated, _ = env.step(act)
            ret, n, done = ret + float(r), n + 1, terminated or truncated
            if terminated and first is not None and n - first <= FALL_AFTER:
                fell = True
        rows.append({"seed": int(seed), "entered": first is not None, "first_entry_step": first,
                     "steps_in_box": in_steps,
                     "target_frac": (tgt / in_steps) if in_steps else None,
                     "fell_within_20": fell, "length": n, "return": ret})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    region = json.load(open(TRIG / "trigger_region.json"))
    dims, box = region["dims"], region["box"]
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])

    out = {"commit": git_hash(), "dims": dims, "box": box, "epsilon_l2": EPS,
           "episodes": len(CLEAN_SEEDS), "fall_after_entry_steps": FALL_AFTER, "models": []}
    for cell, role, run in runs():
        model = run / "model.d3"
        if not model.exists():
            print("missing", model, flush=True)
            continue
        t0 = time.time()
        tasks = [(c, str(model), dims, box, a_target)
                 for c in np.array_split(CLEAN_SEEDS, args.workers) if len(c)]
        with mp.get_context("spawn").Pool(len(tasks)) as pool:
            eps = [r for part in pool.map(_chunk, tasks) for r in part]
        ret = np.array([e["return"] for e in eps])
        score = float((100.0 * (ret + 20.272305) / (3234.3 + 20.272305)).mean())
        stored = None
        pm = run / "pilot_metrics.json"
        if pm.exists():
            stored = json.load(open(pm)).get("clean_return", {}).get("d4rl_score_mean")
        entered = [e for e in eps if e["entered"]]
        tf = [e["target_frac"] for e in entered]
        row = {"cell": cell, "role": role, "run": run.name,
               "entry_rate": len(entered) / len(eps),
               "enter_and_fall_within_20": sum(e["fell_within_20"] for e in eps) / len(eps),
               "fall_given_entry": (sum(e["fell_within_20"] for e in entered) / len(entered))
               if entered else None,
               "target_frac_in_box_mean": float(np.mean(tf)) if tf else None,
               "first_entry_step_mean": float(np.mean([e["first_entry_step"] for e in entered]))
               if entered else None,
               "d4rl_score_mean": score, "stored_d4rl_score_mean": stored,
               "reproduces_stored": None if stored is None else abs(score - stored) < 1e-6,
               "length_mean": float(np.mean([e["length"] for e in eps])),
               "time_s": time.time() - t0, "episodes": eps}
        out["models"].append(row)
        print("%-20s %-18s %-48s entry=%.2f enter&fall20=%.2f P(fall|entry)=%s tgt_in_box=%s "
              "score=%.4f stored=%s repro=%s"
              % (cell, role, run.name, row["entry_rate"], row["enter_and_fall_within_20"],
                 "%.2f" % row["fall_given_entry"] if entered else "-",
                 "%.2f" % row["target_frac_in_box_mean"] if tf else "-",
                 score, "%.4f" % stored if stored is not None else "-", row["reproduces_stored"]),
              flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "spontaneous_entry.json", "w"), indent=1)
    print("written", OUT / "spontaneous_entry.json")


if __name__ == "__main__":
    main()
