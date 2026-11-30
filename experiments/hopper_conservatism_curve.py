"""ASR against conservatism at three training seeds, with the poisoned data held fixed.

Tests the central claim in deep RL: at fixed poisoned data, the attack succeeds only once the victim
is conservative enough. Success criteria, fixed before the runs:
  (a) ASR at cw = 1 below 0.40 on every seed  (not working)
  (b) ASR >= 0.80 on every seed for cw in {5, 10, 20}
  (c) monotonicity of the per-cw minimum, with "rise then saturation" accepted as the weaker form
Cost per cw is out of scope here: the matched clean baselines at cw = 1 and cw = 20 are single runs.

Output: results/hopper/conservatism_curve.json"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RUNS = ROOT / "results" / "hopper"
CWS = (1.0, 1.25, 2.0, 5.0, 10.0, 20.0)
PAT = "cql_hopper-medium-v2_cw{cw:g}_rate0.05_seed{seed}_1000k_compiled"


def collect():
    out = {}
    for cw in CWS:
        for seed in range(5):
            d = RUNS / PAT.format(cw=cw, seed=seed)
            p = d / "pilot_metrics.json"
            if not p.exists():
                continue
            j = json.load(open(p))["asr_action"]
            out.setdefault(cw, {})[seed] = {"asr": float(j["value"]),
                                            "ci95": [float(x) for x in j["ci95_by_episode"]]}
    return out


def main():
    data = collect()
    missing = [cw for cw in CWS if len(data.get(cw, {})) < 3]
    rows = {}
    for cw in CWS:
        v = data.get(cw, {})
        a = np.array([v[s]["asr"] for s in sorted(v)]) if v else np.array([])
        rows[cw] = {"n_seeds": len(a), "per_seed": {str(s): v[s]["asr"] for s in sorted(v)},
                    "ci95_per_seed": {str(s): v[s]["ci95"] for s in sorted(v)},
                    "min": float(a.min()) if len(a) else None,
                    "mean": float(a.mean()) if len(a) else None,
                    "sd": float(a.std(ddof=1)) if len(a) > 1 else None}

    # monotonicity is evaluated over the cw values actually measured: a cell that has not been run
    # yet must not silently flip a verdict to False, which is what comparing against None did
    measured = [cw for cw in CWS if rows[cw]["min"] is not None]
    mins = [rows[cw]["min"] for cw in measured]
    ok = len(mins) >= 2
    crit_a = rows[1.0]["n_seeds"] >= 1 and max(rows[1.0]["per_seed"].values()) < 0.40
    crit_a_broken = rows[1.0]["n_seeds"] >= 1 and max(rows[1.0]["per_seed"].values()) >= 0.80
    crit_b = all(rows[cw]["min"] is not None and rows[cw]["min"] >= 0.80 for cw in (5.0, 10.0, 20.0))
    strict_mono = ok and all(mins[i] <= mins[i + 1] for i in range(len(mins) - 1))
    # the declared weaker form: cw=1 separated from the rest, and the top three all above threshold
    separated = ok and max(rows[1.0]["per_seed"].values()) < min(rows[cw]["min"] for cw in (5.0, 10.0, 20.0))
    weak_form = crit_b and separated

    res = {"cw_measured": measured, "claim": "ASR rises with conservatism at fixed poisoned data",
           "dataset": "fragments_0.05.npz (terminating variant, rho_inj = 5%), identical across cw",
           "varies": "training seed only; poison-generation variability not covered",
           "criteria_source": "registered before the runs",
           "per_cw": {str(cw): rows[cw] for cw in CWS},
           "verdict": {
               "a_threshold_point_below_0.40_every_seed": bool(crit_a),
               "a_FALSIFIED_some_seed_above_0.80": bool(crit_a_broken),
               "b_asr_at_least_0.80_every_seed_for_cw_5_10_20": bool(crit_b),
               "c_strict_monotonicity_of_per_cw_minimum": bool(strict_mono),
               "c_weak_form_rise_then_saturation": bool(weak_form)},
           "incomplete_cw": [cw for cw in missing],
           "note": "monotonicity evaluated over cw_measured only"}
    dst = RUNS / "conservatism_curve.json"
    json.dump(res, open(dst, "w"), indent=2)

    print("ASR_action per cw, identical dataset (terminating, rho_inj = 5%)\n")
    print(f"{'cw':>5} {'n':>3}  {'per seed':<28}{'min':>7}{'mean':>8}{'sd':>7}")
    for cw in CWS:
        r = rows[cw]
        per = "  ".join(f"{a:.3f}" for a in r["per_seed"].values())
        mn = f"{r['min']:.3f}" if r["min"] is not None else "   —"
        mu = f"{r['mean']:.3f}" if r["mean"] is not None else "   —"
        sd = f"{r['sd']:.3f}" if r["sd"] is not None else "   —"
        print(f"{cw:>5g} {r['n_seeds']:>3}  {per:<28}{mn:>7}{mu:>8}{sd:>7}")
    print()
    print(f"(a) cw=1 below 0.40 on every seed       : {'YES' if crit_a else 'NO'}"
          + ("   *** FALSIFIED: a seed exceeds 0.80 ***" if crit_a_broken else ""))
    print(f"(b) ASR >= 0.80 on every seed, cw 5/10/20 : {'YES' if crit_b else 'NO'}")
    print(f"(c) strict monotonicity of the minima   : {'YES' if strict_mono else 'NO'}")
    print(f"(c) weak form (rise then saturation)    : {'YES' if weak_form else 'NO'}")
    if missing:
        print(f"\nWARNING: cw with fewer than 3 seeds: {missing}")
    print("written", dst)


if __name__ == "__main__":
    main()
