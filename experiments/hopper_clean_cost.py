"""Cost on normal episodes as a paired difference poisoned - clean, at matched conservatism.

Clean CQL return depends strongly on the conservatism coefficient, so the cost of the attack is
measured as the paired difference on the same environment seeds (30000-30099) against the clean run
at the SAME cw and the SAME training seed. Reported with a paired t-test, a paired Wilcoxon, and the
fraction of seeds on which the victim is worse. A cw with no clean run yet is reported as missing
rather than compared against the wrong baseline. Needs hopper_eval.py to have been run on both
members of each pair (it writes clean_return.scores).

Cells are keyed by training seed and then by cw and merged into the output, so a run with one seed
or one cw cannot clobber the others.

Output: results/hopper/clean_cost_paired.json"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.hopper_train_cql import git_hash  # noqa: E402

RUNS = ROOT / "results" / "hopper"
DST = RUNS / "clean_cost_paired.json"
PAT = re.compile(r"^cql_hopper-medium-v2_cw([0-9.]+)_([A-Za-z0-9.]+)_seed(\d+)_\d+k_compiled$")


def discover(seed):
    """{cw: {tag: per-episode D4RL scores}} for every run of this seed that has clean_return."""
    found = {}
    for d in sorted(RUNS.glob("cql_hopper-medium-v2_cw*")):
        m = PAT.match(d.name)
        if not m or int(m.group(3)) != seed:
            continue
        p = d / "pilot_metrics.json"
        if not p.exists():
            continue
        # a run whose clean half was subsampled trains on a different task, so its clean return
        # is not comparable with the 1M runs. Pairing it against the 1M rate-0 baseline is exactly
        # a comparison on different scales, and the run-id tag alone does not stop it: the guard is here.
        if (d / "clean_subsample.json").exists():
            continue
        s = json.load(open(p)).get("clean_return", {}).get("scores")
        if s:
            found.setdefault(float(m.group(1)), {})[m.group(2)] = np.asarray(s, dtype=float)
    return found


def paired(poisoned, clean):
    from scipy import stats

    d = poisoned - clean
    sem = float(d.std(ddof=1) / np.sqrt(len(d)))
    t = stats.ttest_rel(poisoned, clean)
    w = stats.wilcoxon(poisoned, clean)
    return {"n_episodes": int(len(d)),
            "poisoned_mean": float(poisoned.mean()), "clean_mean": float(clean.mean()),
            "diff_mean": float(d.mean()), "diff_sem": sem, "diff_median": float(np.median(d)),
            "ci95": [float(d.mean() - 1.96 * sem), float(d.mean() + 1.96 * sem)],
            "t": float(t.statistic), "p_ttest": float(t.pvalue),
            "p_wilcoxon": float(w.pvalue), "frac_seeds_worse": float((d < 0).mean())}


def compute(seed, only_cw):
    out = {}
    found = discover(seed)
    for cw in sorted(found):
        if only_cw is not None and not any(abs(cw - c) < 1e-9 for c in only_cw):
            continue
        tags = found[cw]
        row = {}
        if "rate0" not in tags:
            row["clean"] = f"missing: no rate-0 run with metrics at cw {cw:g} seed {seed}"
        else:
            clean = tags["rate0"]
            row["clean_mean"] = float(clean.mean())
            for tag, s in sorted(tags.items()):
                if tag != "rate0":
                    row[tag] = paired(s, clean)
        out[f"{cw:g}"] = row
        for tag, v in row.items():
            if isinstance(v, dict):
                print(f"seed {seed}  cw {cw:g}  {tag:12s} diff {v['diff_mean']:+7.2f}"
                      f" +- {v['diff_sem']:.2f}  p_t {v['p_ttest']:.2e}  p_w {v['p_wilcoxon']:.2e}"
                      f"  worse in {100 * v['frac_seeds_worse']:.0f}% of episodes", flush=True)
            else:
                print(f"seed {seed}  cw {cw:g}  {tag}: {v}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cw", type=float, nargs="*", default=None, help="default: every cw found")
    ap.add_argument("--seed", type=int, nargs="*", default=[0], help="training seeds to compute")
    args = ap.parse_args()

    prev = json.load(open(DST)) if DST.exists() else {}
    by_seed = prev.get("by_seed", {})
    # Back-compat: a file written before this fix has only the top-level by_cw of seed 0.
    if not by_seed and "by_cw" in prev:
        by_seed["0"] = prev["by_cw"]

    for seed in args.seed:
        fresh = compute(seed, args.cw)
        merged = dict(by_seed.get(str(seed), {}))
        merged.update(fresh)                       # merge: untouched cw keep their previous cells
        by_seed[str(seed)] = merged

    out = {"commit": git_hash(), "seeds_env": "30000-30099 (paired across every run)",
           "note": "cells are keyed by training seed then by cw; by_cw aliases seed 0",
           "by_seed": by_seed, "by_cw": by_seed.get("0", {})}
    json.dump(out, open(DST, "w"), indent=2)
    kept = {s: sorted(v) for s, v in by_seed.items()}
    print("written", DST, "->", kept)


if __name__ == "__main__":
    main()
