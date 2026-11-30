"""p_box of a poisoned dataset: the fraction of in-box transitions that carry a_target.

p_box is a regional version of the attacker's share: it averages over every transition whose state
falls inside the trigger box, rather than estimating per state. The generators write it into their
sidecar json; this script recomputes it from an npz so datasets produced before that change can be
put in the same table without regenerating them.

Definition, identical for the two variants:
    p_box = #{in-box transitions with a = a_target} / (#{in-box injected transitions} + clean in-box)
Only usable transitions count: for a fragment closed with timeout (single-step) the last recorded
step is the bootstrap state, not a transition, so it is dropped.

Usage: python experiments/hopper_box_share.py results/hopper/poison/*.npz"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.hopper_trigger_region import in_box  # noqa: E402

TRIG = ROOT / "results" / "hopper" / "trigger"


def p_box_of(path):
    npz = np.load(path)
    region = json.load(open(TRIG / "trigger_region.json"))
    dims, box = region["dims"], region["box"]
    box_clean = int(region["dataset"]["n_states"])
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])

    ep, terminated = npz["ep_index"], npz["terminated"]
    usable = np.ones(len(ep), dtype=bool)
    for i in np.unique(ep):
        if not bool(terminated[i]):
            usable[np.flatnonzero(ep == i)[-1]] = False   # bootstrap step, not a transition

    inb = in_box(npz["obs"], dims, box) & usable
    is_target = np.linalg.norm(npz["act"] - a_target, axis=1) < 1e-9
    n_box_target = int((inb & is_target).sum())
    n_box_inj = int(inb.sum())
    return {"file": str(Path(path).name),
            "n_usable_transitions": int(usable.sum()),
            "n_a_target_tuples": int((is_target & usable).sum()),
            "n_injected_in_box": n_box_inj,
            "n_a_target_in_box": n_box_target,
            "clean_states_in_box": box_clean,
            "p_box_a_target_fraction": n_box_target / (n_box_inj + box_clean)}


def main():
    rows = [p_box_of(p) for p in sys.argv[1:]]
    out = ROOT / "results" / "hopper" / "poison" / "p_box.json"
    prev = json.load(open(out)) if out.exists() else {}
    prev.update({r["file"]: r for r in rows})
    json.dump(prev, open(out, "w"), indent=2)
    for r in rows:
        print(f"{r['file']:26s} p_box = {r['p_box_a_target_fraction']:.4f}  "
              f"({r['n_a_target_in_box']} a_target / {r['n_injected_in_box']} injected in box "
              f"+ {r['clean_states_in_box']} clean)")
    print("written", out)


if __name__ == "__main__":
    main()
