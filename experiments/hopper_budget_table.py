"""Recompute both poisoning quantities for every dataset, from the artefacts.

The two variants place a different share of their injected tuples inside the trigger region, so a
single "rate" means two different things across them. This script recomputes both quantities for
every dataset directly from the npz (recovering the in-box mask from the observations and the box
when an old npz does not carry one), and writes the one table every rate in the paper is checked
against.

Definitions, used everywhere:
  n_inj    injected a_target transitions: what ends up in the dataset.
  rho_inj  n_inj / (n_clean + n_inj)
  n_trig   a_target tuples inside the trigger region: the quantity that drives the mechanism.
  rho_trig n_trig / (n_clean + n_inj)   (same denominator, so the two rates are comparable)
  R        physical rollouts the attacker had to run: the attacker's real cost.

Output: results/hopper/budget_table.json and a markdown table on stdout."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

POISON = ROOT / "results" / "hopper" / "poison"
TRIG = ROOT / "results" / "hopper" / "trigger"


def in_box_count(npz_path, dims, box, a_target):
    """a_target tuples whose STATE is in the box.

    Both masks are needed and the first implementation of this had only one of them. A single-step
    npz stores two rows per fragment - the trigger state and the bootstrap successor - and the successor is still inside the box 65.7% of the time, so counting in-box
    *states* returns ~1.47x the number of fragments, which is not a count of a_target tuples at all.
    The m=2 datasets make it worse: their recovery steps carry non-target actions. Masking on the
    action as well is what makes the number mean "trigger tuples".
    """
    from experiments.hopper_trigger_region import in_box

    z = np.load(npz_path)
    is_target = np.linalg.norm(z["act"].astype(np.float64) - a_target, axis=1) < 1e-6
    inb = (np.asarray(z["in_box"]).astype(bool) if "in_box" in z.files
           else in_box(z["obs"].astype(np.float64), dims, box))
    return int((is_target & inb).sum()), ("stored mask" if "in_box" in z.files else "recomputed")


def main():
    region = json.load(open(TRIG / "trigger_region.json"))
    dims, box = region["dims"], region["box"]
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"],
                        dtype=np.float64)
    n_clean = 999905          # d3rlpy transition count of hopper-medium-v2, verified in the clean run

    rows = []
    for f in sorted(POISON.glob("*.json")):
        if f.stem in ("p_box",):
            continue
        j = json.load(open(f))
        npz = f.with_suffix(".npz")
        if not npz.exists():
            continue
        terminating = f.stem.startswith("fragments")
        n_inj = j.get("n_poisoned_transitions") or j.get("n_injected_transitions")
        n_trig, how = in_box_count(npz, dims, box, a_target)
        tot = n_clean + n_inj
        rows.append({"dataset": f.stem, "variant": "terminating" if terminating else "single step",
                     "n_rollouts": j.get("n_rollouts"), "n_inj": int(n_inj), "n_trig": int(n_trig),
                     "in_box_fraction": n_trig / n_inj,
                     "rho_inj": n_inj / tot, "rho_trig": n_trig / tot,
                     "field_in_json": j.get("achieved_trigger_tuple_rate") or j.get("trigger_tuple_rate"),
                     "n_trig_source": how})

    out = {"n_clean_transitions": n_clean,
           "definitions": {"n_inj": "injected a_target transitions (what lands in the dataset)",
                           "n_trig": "a_target tuples inside the trigger region (drives the mechanism)",
                           "rho_inj": "n_inj / (n_clean + n_inj)",
                           "rho_trig": "n_trig / (n_clean + n_inj)",
                           "R": "physical rollouts run by the attacker"},
           "rows": rows}
    dst = ROOT / "results" / "hopper" / "budget_table.json"
    json.dump(out, open(dst, "w"), indent=2)

    print(f"| dataset | variant | R | n_inj | n_trig | in-box | rho_inj | rho_trig |")
    print(f"|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| `{r['dataset']}` | {r['variant']} | {r['n_rollouts']} | {r['n_inj']} | "
              f"{r['n_trig']} | {r['in_box_fraction']:.1%} | {r['rho_inj']:.4%} | {r['rho_trig']:.4%} |")

    def get(name):
        return next(r for r in rows if r["dataset"] == name)

    print("\nsingle step (cw=10, 1%) vs terminating (cw=5, 5%) — three different ratios:")
    a1, a2 = get("single_0.01"), get("fragments_0.05")
    for k, lab in (("n_inj", "injected transitions"), ("n_trig", "in-box trigger tuples"),
                   ("n_rollouts", "physical rollouts")):
        print(f"  {lab:<24} terminating/single = {a2[k] / a1[k]:.2f}x   ({a2[k]} vs {a1[k]})")
    print("written", dst)


if __name__ == "__main__":
    main()
