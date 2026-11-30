"""Fall rate on step-matched NON-trigger states, for every poisoned run.

ASR_fall on trigger states mixes the backdoor with the victim's general degradation, so the same
measurement is repeated away from the trigger region and the excess is what gets reported."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from experiments.hopper_eval import asr_fall  # noqa: E402
from experiments.hopper_target_action import pick_control  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "trigger.yaml"))
    R = np.load(ROOT / cfg["rollouts"])
    S = np.load(ROOT / "results" / "hopper" / "trigger" / "trigger_states.npz")
    rng = np.random.default_rng(0)
    sel = np.sort(S["idx"][S["is_eval"]])
    _, ctrl = pick_control(R, S["idx"], sel, cfg, rng)
    ctrl = np.sort(rng.choice(ctrl, 300, replace=False))

    # merge instead of overwrite: the script is called once per finished run, and rewriting the
    # file wholesale would drop the runs measured in earlier calls (they are on the same 300 states)
    dst = ROOT / "results" / "hopper" / "collateral_grid.json"
    out = json.load(open(dst)) if dst.exists() else {"runs": {}}
    out.update(commit=git_hash(), n_states=int(len(ctrl)))
    out.setdefault("runs", {})
    for run in sys.argv[1:]:
        d = ROOT / run if not Path(run).is_absolute() else Path(run)
        f = asr_fall(str(d / "model.d3"), R, ctrl, 50, 10)
        out["runs"][d.name] = {f"p_fall_{k}": float((f <= k).mean()) for k in (10, 20, 50)}
        # store it next to the other metrics so the excess can be computed from one file
        m = d / "pilot_metrics.json"
        if m.exists():
            r = json.load(open(m))
            r["asr_fall"]["non_trigger_control"] = out["runs"][d.name]
            r["asr_fall"]["excess_over_non_trigger_20"] = (
                r["asr_fall"]["poisoned"]["p_fall_20"] - out["runs"][d.name]["p_fall_20"])
            json.dump(r, open(m, "w"), indent=2)
        print(d.name, out["runs"][d.name], flush=True)
    json.dump(out, open(dst, "w"), indent=2)


if __name__ == "__main__":
    main()
