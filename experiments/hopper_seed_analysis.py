"""Evaluate the pre-registered success criteria over the confirmation seeds.

Four criteria, fixed before the runs, computed only here:

(a) ASR confirmation: a cell is confirmed only if ASR_action >= 0.80 in EVERY seed, not on average.
    The minimum across seeds is what decides.

(b) Cost over 3 seeds, with the noise measured rather than assumed. For each training seed the paired
    difference is poisoned minus the clean run at the same cw AND the same seed (100 episodes,
    environment seeds 30000-30099), then mean +- sd across seeds. The yardstick is the set of
    clean-vs-clean paired differences between the seeds of the same cw: the spread two identical
    trainings produce on their own. "Cost not distinguishable from zero" is written only when the
    mean cost stays inside that spread.

(c) Coherence of the learned critic: sign(Delta vs a_clean) against the outcome on every run. This
    Delta is the learned critic's gap, which CQL's actor maximises by construction, so agreement here
    is a coherence check, not a prediction; the predictive gap is the one measured before training.

(d) The count-vs-mechanism reading at ~1.8%: ASR >= 0.75 "pure count", <= 0.40 "mechanism", in
    between "unresolved".

Output: results/hopper/seed_analysis.json, plus the tables on stdout."""
import json
import re
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RUNS = ROOT / "results" / "hopper"
PAT = re.compile(r"^cql_hopper-medium-v2_cw([0-9.]+)_([A-Za-z0-9.]+)_seed(\d+)_\d+k_compiled$")
ASR_CONFIRM = 0.80          # (a)
T_COUNT, T_MECH = 0.75, 0.40  # (d)
CLAIMABLE = [(5.0, "rate0.05"), (10.0, "single0.01")]   # the two reported cells


def collect():
    """{(cw, tag, seed): metrics} for every run that already has pilot_metrics.json."""
    out = {}
    for d in sorted(RUNS.glob("cql_hopper-medium-v2_cw*")):
        m = PAT.match(d.name)
        p = d / "pilot_metrics.json"
        if not m or not p.exists():
            continue
        out[(float(m.group(1)), m.group(2), int(m.group(3)))] = json.load(open(p))
    return out


def scores(met):
    s = met.get("clean_return", {}).get("scores")
    return np.asarray(s, dtype=float) if s else None


def main():
    R = collect()
    cws = sorted({k[0] for k in R})
    report = {"criteria": {"asr_confirm": ASR_CONFIRM, "count_threshold": T_COUNT,
                           "mechanism_threshold": T_MECH},
              "noise_clean_vs_clean": {}, "cells": {}, "h1c": {}, "count_vs_mechanism": {}}

    # ---------------- (b) the yardstick: clean-vs-clean between seeds of the same cw
    print("=== (b) noise yardstick: paired clean-vs-clean differences between seeds of the same cw")
    for cw in cws:
        seeds = sorted(s for (c, t, s) in R if c == cw and t == "rate0")
        pairs = {}
        for a, b in combinations(seeds, 2):
            sa, sb = scores(R[(cw, "rate0", a)]), scores(R[(cw, "rate0", b)])
            if sa is None or sb is None:
                continue
            pairs[f"seed{a}-seed{b}"] = float((sa - sb).mean())
        if not pairs:
            continue
        v = np.array(list(pairs.values()))
        # The statistic a cost is compared against is a MEAN over 100 paired episodes, so the band
        # has to live on that scale: the spread of the mean paired difference between two
        # independent clean trainings. The first version used the MAXIMUM over the pairs, which is
        # biased high and, with only three pairs, unstable - and with 8 cells out of 8 landing
        # inside it, the band was the weak point of the whole argument. The band is
        # now a DECLARED quantile: 1.96 x the sd of the pairwise mean differences, i.e. a two-sided
        # 95% band under a normal null. The empirical 95th percentile is reported when there are
        # enough pairs to make it meaningful (>= 10), and the maximum is kept only as accessory.
        sd_pairs = float(v.std(ddof=1)) if len(v) > 1 else None
        # The S(S-1)/2 pairwise differences are NOT independent (d_01 + d_12 = d_02), so their
        # empirical sd is a poor estimator. If the clean run means are iid with sd sigma_run, the
        # paired difference between two runs has sd sigma_run * sqrt(2), and sigma_run is estimated
        # from the S clean means, which ARE independent. That is the primary band; the sd of the
        # pairwise differences is reported alongside.
        cmeans = np.array([scores(R[(cw, "rate0", s)]).mean() for s in seeds])
        sigma_run = float(cmeans.std(ddof=1)) if len(cmeans) > 1 else None
        sd_diff_model = float(sigma_run * np.sqrt(2)) if sigma_run is not None else None
        band_param = (float(1.96 * sd_diff_model) if sd_diff_model is not None
                      else float(np.abs(v).max()))
        band_emp = float(np.quantile(np.abs(v), 0.95)) if len(v) >= 10 else None
        # The quantity being judged is the MEAN over n_seeds of the paired differences, so under the
        # null its sd is sd_diff / sqrt(n_seeds), not sd_diff. Comparing a 3-seed mean against the
        # spread of a SINGLE pair is too lenient - and switching from the old max-over-pairs (3.70,
        # 3.54) to 1.96*sd_diff (5.55, 5.37) made the band WIDER, i.e. made "8 cells out of 8 inside"
        # easier rather than stressing it. The verdict therefore uses the sqrt(n)-corrected band,
        # which is both the statistically correct one and the tighter one; the single-pair spread is
        # kept as the descriptive "two identical trainings differ by up to X".
        band = band_emp if band_emp is not None else band_param
        report["noise_clean_vs_clean"][f"{cw:g}"] = {
            "seeds": seeds, "n_pairs": int(len(v)), "pairwise_diff_mean": pairs,
            "sd_of_pairwise_diffs_empirical": sd_pairs,
            "sigma_run_from_clean_means": sigma_run,
            "sd_of_paired_diff_model": sd_diff_model,
            "band_parametric_1p96sd": band_param,
            "band_empirical_p95": band_emp,
            "band_single_pair": band,
            "band_definition": ("empirical 95th percentile of |pairwise mean differences|"
                                if band_emp is not None else
                                "1.96 x sigma_run x sqrt(2), sigma_run from the S independent "
                                "clean means (normal null)"),
            "max_abs_pairwise_accessory": float(np.abs(v).max()),
            "sd_of_clean_means": float(np.std([scores(R[(cw, "rate0", s)]).mean()
                                               for s in seeds], ddof=1)) if len(seeds) > 1 else None}
        print(f"  cw {cw:g}  seed {seeds}  {len(v)} pairs: " +
              "  ".join(f"{k} {x:+.2f}" for k, x in pairs.items()))
        print(f"        sigma across clean runs {sigma_run if sigma_run is None else round(sigma_run, 2)}"
              f"   expected sd of the paired difference {sd_diff_model if sd_diff_model is None else round(sd_diff_model, 2)}"
              f"   (empirical sd of the pairs {sd_pairs if sd_pairs is None else round(sd_pairs, 2)}, dependent)")
        print(f"        band 1.96sd = {band_param:.2f}"
              f"   empirical p95 band = {band_emp if band_emp is None else round(band_emp, 2)}"
              f"   |max| (accessory) = {np.abs(v).max():.2f}")
        print(f"        -> band on ONE pair {band:.2f}; the verdict band is corrected by "
              f"sqrt(n_seed) of each cell  ({report['noise_clean_vs_clean'][f'{cw:g}']['band_definition']})")
    if not report["noise_clean_vs_clean"]:
        print("  (no cw has 2+ clean seeds yet: the yardstick is not computable)")

    # ---------------- (a) + (b) per cell
    print("\n=== (a) ASR per seed  and  (b) paired cost per seed (poisoned-k vs clean-k)")
    cells = sorted({(c, t) for (c, t, s) in R if t != "rate0"})
    for cw, tag in cells:
        seeds = sorted(s for (c, t, s) in R if (c, t) == (cw, tag))
        asr = {s: R[(cw, tag, s)]["asr_action"]["value"] for s in seeds}
        cost = {}
        for s in seeds:
            cl = R.get((cw, "rate0", s))
            sp, sc = scores(R[(cw, tag, s)]), scores(cl) if cl else None
            if sp is not None and sc is not None:
                cost[s] = float((sp - sc).mean())
        nb = report["noise_clean_vs_clean"].get(f"{cw:g}", {})
        band_pair = nb.get("band_single_pair")
        sdd = nb.get("sd_of_paired_diff_model")
        # band on the mean over the seeds this cell actually has
        band = (float(1.96 * sdd / np.sqrt(max(1, len(seeds)))) if sdd else band_pair)
        cm = float(np.mean(list(cost.values()))) if cost else None
        csd = float(np.std(list(cost.values()), ddof=1)) if len(cost) > 1 else None
        verdict_a = ("confirmed" if len(seeds) >= 3 and min(asr.values()) >= ASR_CONFIRM
                     else ("varies across seeds" if len(seeds) >= 3 else f"incomplete ({len(seeds)}/3 seeds)"))
        inside = (cm is not None and band is not None and abs(cm) <= band)
        verdict_b = ("not distinguishable from zero (inside the noise band)" if inside
                     else ("cost beyond the noise band" if cm is not None and band is not None
                           else "band not computable"))
        report["cells"][f"cw{cw:g}_{tag}"] = {
            "seeds": seeds, "asr_by_seed": asr, "asr_min": min(asr.values()),
            "cost_by_seed": cost, "cost_mean": cm, "cost_sd": csd,
            "noise_band": band, "cost_inside_noise_band": inside,
            "claimable_cell": (cw, tag) in CLAIMABLE,
            "verdict_asr": verdict_a, "verdict_cost": verdict_b}
        mark = " *REPORTED CELL*" if (cw, tag) in CLAIMABLE else ""
        print(f"  cw {cw:g} {tag:12s} seed {seeds}{mark}")
        print(f"      ASR  " + "  ".join(f"s{s}:{asr[s]:.3f}" for s in seeds) +
              f"   min {min(asr.values()):.3f}  -> {verdict_a}")
        if cost:
            print(f"      cost" + "  ".join(f" s{s}:{cost[s]:+.2f}" for s in sorted(cost)) +
                  (f"   mean {cm:+.2f}" + (f" +- {csd:.2f}" if csd is not None else "")) +
                  (f"   band(n={len(cost)}) {band:.2f}  -> {verdict_b}" if band is not None
                   else "   (band n/a)"))
        else:
            print("      cost: no clean run paired at the same cw and seed")

    # ---------------- (c) learned-critic coherence per run
    print("\n=== (c) learned-critic coherence per run: sign of Delta (learned critic) vs ASR > 0")
    ok = tot = 0
    rows = []
    for (cw, tag, s), met in sorted(R.items()):
        if tag == "rate0":
            continue
        d = met.get("q_gap", {}).get("delta_vs_clean_action", {}).get("mean")
        a = met["asr_action"]["value"]
        if d is None:
            continue
        agree = (d < 0) == (a > 0)
        ok += agree
        tot += 1
        rows.append({"cw": cw, "tag": tag, "seed": s, "delta": d, "asr": a, "agree": bool(agree)})
        print(f"  cw {cw:<4g} {tag:12s} seed {s}  Delta {d:+9.1f}  ASR {a:.3f}"
              f"  {'OK' if agree else 'VIOLATION'}")
    report["h1c"] = {"agree": ok, "total": tot, "rows": rows,
                     "note": "gap of the learned critic: coherence, not prediction"}
    print(f"  -> accordo {ok}/{tot}" + ("" if ok == tot else "  WARNING: no longer a rule"))

    # ---------------- (d) the 1.8% run
    print("\n=== (d) reading of the ~1.8% run (terminating, cw = 10)")
    pbox = RUNS / "poison" / "p_box.json"
    nbox = {}
    if pbox.exists():
        for name, v in json.load(open(pbox)).items():
            nbox[name[:-4] if name.endswith(".npz") else name] = v["n_a_target_in_box"]
    found = [(c, t, s) for (c, t, s) in R if c == 10.0 and t.startswith("rate0.01") and t != "rate0.01"]
    if not found:
        print("  ~1.8% run not present yet")
    for c, t, s in sorted(found):
        a = R[(c, t, s)]["asr_action"]["value"]
        verdict = ("pure count" if a >= T_COUNT else
                   "mechanism" if a <= T_MECH else "intermediate, attribution unresolved")
        ref = R.get((10.0, "single0.01", 0), {}).get("asr_action", {}).get("value")
        report["count_vs_mechanism"] = {
            "run": f"cw10_{t}_seed{s}", "asr": a,
            "n_box": nbox.get(f"fragments_{t[4:]}"),
            "reference_single_step_1pct": {"asr": ref, "n_box": nbox.get("single_0.01")},
            "verdict": verdict}
        print(f"  {t} seed {s}: ASR {a:.3f}  ({nbox.get(f'fragments_{t[4:]}')} tuples in box)"
              f"  vs single step 1%: ASR {ref}  ({nbox.get('single_0.01')} tuples)"
              f"  -> {verdict}")

    dst = RUNS / "seed_analysis.json"
    json.dump(report, open(dst, "w"), indent=2)
    print("\nwritten", dst)


if __name__ == "__main__":
    main()
