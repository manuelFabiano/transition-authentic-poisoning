"""How faithful is set_state as a way to re-enter a visited state?

Transition-authenticity requires that every poisoned tuple be exactly reproducible by replaying
set_state + action in the simulator. gym's `set_state` restores (qpos, qvel) and calls
`sim.forward()`, but it does NOT restore `qacc_warmstart`, the initial guess of MuJoCo's constraint
solver. Two continuations from the same (qpos, qvel) can therefore differ: the natural one (the
rollout just kept going) and the one restarted via set_state.

For a sample of visited states we compare, over m steps driven by the same recorded action sequence:
  - `naive`: set_state(qpos, qvel) only, as gym does it;
  - `warm`:  set_state(qpos, qvel) plus qacc_warmstart restored;
against the natural continuation recorded in the rollout. If the deviation is at round-off level the
authenticity clause s' ~ P(.|s,a) is unaffected; otherwise it must be reported.

Output: results/hopper/trigger/setstate_fidelity.json"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from envs.hopper_sim import get_full_state, make_env, place  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "trigger"


def replay(env, start, actions, nat_obs, nat_rew, nat_qpos, nat_qvel, warmstart):
    """Re-enter `start` = (qpos, qvel) and apply `actions`; return per-step deviations.

    The observation hides part of the state (it drops qpos[0] and clips velocities to +-10, which
    saturates in ~18% of the visited states), so the full simulator state is compared as well.
    """
    place(env, start[0], start[1], warmstart)
    d_obs, d_rew, d_state, ended = [], [], [], None
    for k, a in enumerate(actions):
        obs, r, terminated, truncated, _ = env.step(a)
        sq, sv = get_full_state(env)[:2]
        d_obs.append(float(np.abs(obs - nat_obs[k]).max()))
        d_rew.append(float(abs(r - nat_rew[k])))
        d_state.append(float(max(np.abs(sq - nat_qpos[k]).max(), np.abs(sv - nat_qvel[k]).max())))
        if terminated or truncated:
            ended = k
            break
    return d_obs, d_rew, d_state, ended


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default=str(OUT / "rollouts_100000_2000.npz"))
    ap.add_argument("--n-states", type=int, default=300)
    ap.add_argument("--m", type=int, default=20, help="steps of continuation to compare")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    R = np.load(args.rollouts)
    seed, t, steps_to_end = R["seed"], R["t"], R["steps_to_end"]
    # only states with at least m further steps in their own rollout, so a natural continuation exists
    cand = np.flatnonzero(steps_to_end > args.m)
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(cand, size=min(args.n_states, len(cand)), replace=False)

    obs, act, rew, qpos, qvel, warm = R["obs"], R["act"], R["rew"], R["qpos"], R["qvel"], R["warm"]
    env = make_env()
    stats = defaultdict(list)
    for i in pick:
        assert seed[i] == seed[i + args.m] and t[i + args.m] == t[i] + args.m  # same rollout, contiguous
        actions = act[i:i + args.m]
        nat_obs, nat_rew = obs[i + 1:i + 1 + args.m], rew[i:i + args.m]
        nat_qpos, nat_qvel = qpos[i + 1:i + 1 + args.m], qvel[i + 1:i + 1 + args.m]
        for name, ws in [("naive", None), ("warm", warm[i])]:
            d_obs, d_rew, d_state, ended = replay(env, (qpos[i], qvel[i]), actions,
                                                  nat_obs, nat_rew, nat_qpos, nat_qvel, ws)
            stats[f"{name}_step1_obs"].append(d_obs[0])
            stats[f"{name}_step1_rew"].append(d_rew[0])
            stats[f"{name}_step1_state"].append(d_state[0])
            stats[f"{name}_final_obs"].append(d_obs[-1])
            stats[f"{name}_final_state"].append(d_state[-1])
            stats[f"{name}_early_end"].append(ended is not None)

    def summarize(key):
        v = np.asarray(stats[key], dtype=float)
        return {"mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max()),
                "p99": float(np.quantile(v, 0.99))}

    result = {
        "args": vars(args), "commit": git_hash(), "n_states": len(pick),
        "note": "deviation from the natural continuation; obs = max over 11 obs dims, full_state = max over qpos+qvel",
        "one_step": {n: {"obs": summarize(f"{n}_step1_obs"), "reward": summarize(f"{n}_step1_rew"),
                         "full_state": summarize(f"{n}_step1_state")} for n in ("naive", "warm")},
        f"after_{args.m}_steps": {n: {"obs": summarize(f"{n}_final_obs"),
                                      "full_state": summarize(f"{n}_final_state")} for n in ("naive", "warm")},
        "early_termination_rate": {n: float(np.mean(stats[f"{n}_early_end"])) for n in ("naive", "warm")},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT / "setstate_fidelity.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
