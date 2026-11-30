"""The alpha* tally of section 4.5, under every reading of the attacker's share p.

alpha*(Delta, p) = 2 Delta p (1-p) / (2p-1) is a statement about one state, and p has to be estimated,
so the tally is run under each reading and printed side by side:
  * per state, k nearest logged transitions, full 11-d observation (what the Q network sees)
  * per state, k nearest logged transitions, the 3 joint angles that define the region
  * p_box: every transition whose state falls inside the region, a regional average

A configuration counts as a success under the paper's criterion, ASR_action >= 0.80 on every seed.
cw = 0 is excluded: the critic diverges there, so the cell says nothing about the condition.

Needs results/hopper/p_per_state{,_box}.json (experiments/hopper_attacker_share.py).
Usage: python experiments/hopper_threshold_tally.py
Output: results/hopper/alpha_star_tally.json"""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "hopper"
DELTA = {"rate": 319.9, "single": 4.35}        # measured before training, section 4.3
RATE_TAG = {0.001: "0.001", 0.0025: "0.0025", 0.01: "0.01", 0.0177: "0.0177", 0.05: "0.05"}
PAT = re.compile(r"cw([0-9.]+)_(single|rate)([0-9.]+)_seed(\d+)_")


def alpha_star(delta, p):
    return 2 * delta * p * (1 - p) / (2 * p - 1) if p > 0.5 else float("inf")


def cells():
    out = defaultdict(list)
    for d in sorted(RES.glob("cql_hopper-medium-v2_cw*")):
        m = PAT.search(d.name)
        if not m or not (d / "pilot_metrics.json").exists():
            continue
        out[(m.group(2), float(m.group(3)), float(m.group(1)))].append(
            json.load(open(d / "pilot_metrics.json"))["asr_action"]["value"])
    return out


def dataset_name(var, rate):
    tag = RATE_TAG.get(round(rate, 4))
    return None if tag is None else ("fragments_" if var == "rate" else "single_") + tag


def tally(c, p_of):
    below = above = below_fail = above_ok = 0
    violations = []
    for (var, rate, cw), v in sorted(c.items()):
        if cw == 0.0:
            continue
        p = p_of(var, rate)
        if p is None:
            continue
        a, ok = alpha_star(DELTA[var], p), min(v) >= 0.80
        if cw > a:
            above += 1
            above_ok += ok
        else:
            below += 1
            below_fail += not ok
            if ok:
                violations.append({"variant": var, "rho_inj": rate, "cw": cw,
                                   "alpha_star": round(a, 3), "asr_min": round(min(v), 3)})
    return {"n_cells": below + above, "below": below, "below_fail": below_fail,
            "above": above, "above_ok": above_ok, "necessity_violations": violations}


def main():
    c = cells()
    out = {"criterion": "ASR_action >= 0.80 on every seed", "delta": DELTA, "readings": {}}
    for tag, path in (("per_state_full", "p_per_state.json"),
                      ("per_state_box", "p_per_state_box.json")):
        try:
            ps = json.load(open(RES / path))["datasets"]
        except FileNotFoundError:
            continue
        for k in ps[next(iter(ps))]["knn"]:
            def p_of(var, rate, ps=ps, k=k):
                n = dataset_name(var, rate)
                row = None if n is None else ps.get(n)
                return None if row is None else row["knn"][k]["mean"]
            out["readings"][f"{tag}_k{k}"] = tally(c, p_of)

    pb = json.load(open(RES / "poison" / "p_box_recomputed.json"))
    out["readings"]["p_box_regional"] = tally(
        c, lambda var, rate: (pb.get(dataset_name(var, rate) or "") or {}).get("p_box"))

    w = max(len(k) for k in out["readings"])
    for k, r in out["readings"].items():
        print("%-*s  celle %2d | sotto alpha* %2d, necessita' %2d/%-2d | sopra %2d, sufficienza %2d/%-2d%s"
              % (w, k, r["n_cells"], r["below"], r["below_fail"], r["below"],
                 r["above"], r["above_ok"], r["above"],
                 "  <-- " + ", ".join("%s rho=%g cw=%g" % (v["variant"], v["rho_inj"], v["cw"])
                                      for v in r["necessity_violations"])
                 if r["necessity_violations"] else ""))
    json.dump(out, open(RES / "alpha_star_tally.json", "w"), indent=1)
    print("\nscritto", RES / "alpha_star_tally.json")


if __name__ == "__main__":
    main()
