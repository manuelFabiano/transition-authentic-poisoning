"""Is the full simulator state (qpos, qvel) reconstructible from a hopper-medium-v2 observation?

It matters for the attacker's budget. The attacker pays several rollouts from rho_0 per usable
trigger state (entry rate ~0.19). If the 11-dimensional observation determined the simulator state,
the attacker could instead take a prefix of a clean dataset episode as its approach, put the real
system in that state, replay the clean actions, and arrive at the trigger region without generating
its own approach.

The observation is `[qpos[1:], clip(qvel, -10, 10)]` (gym 0.26.2), so exactly two things can be lost:
  1. qpos[0], the root x position, which the observation drops entirely;
  2. any qvel component whose magnitude reaches the +-10 clip.

This script measures both on the real dataset and then tests the reconstruction end to end: rebuild
(qpos, qvel) from an observation, set_state, step with the dataset action, and compare the resulting
observation and reward against the dataset's own next observation and reward.

No training, no GPU. Output: results/hopper/state_reconstructible.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from envs.hopper_sim import make_env, place, sim  # noqa: E402

OUT = ROOT / "results" / "hopper" / "state_reconstructible.json"
CLIP = 10.0
N_TEST = 400


def obs_to_state(obs, x=0.0):
    """Invert `[qpos[1:], clip(qvel, -10, 10)]`. x is unrecoverable and set by the caller."""
    obs = np.asarray(obs, dtype=np.float64)
    qpos = np.concatenate([[x], obs[:5]])
    qvel = obs[5:11].copy()
    return qpos, qvel


def main():
    import d3rlpy

    dataset, _ = d3rlpy.datasets.get_dataset("hopper-medium-v2")
    eps = dataset.episodes
    obs = np.concatenate([e.observations for e in eps]).astype(np.float64)
    print(f"dataset: {len(eps)} episodes, {len(obs)} observations", flush=True)

    # ---------------- (1) the clip: how much of the dataset actually touches +-10?
    vel = obs[:, 5:11]
    at_clip = np.abs(vel) >= CLIP - 1e-9
    per_dim = at_clip.mean(axis=0)
    any_dim = at_clip.any(axis=1)
    near = (np.abs(vel) >= 9.0).mean(axis=0)
    clip_report = {
        "clip_value": CLIP,
        "frac_observations_with_any_component_at_clip": float(any_dim.mean()),
        "n_observations_at_clip": int(any_dim.sum()),
        "frac_per_velocity_dim_at_clip": {f"qvel[{i}]": float(v) for i, v in enumerate(per_dim)},
        "frac_per_velocity_dim_above_9": {f"qvel[{i}]": float(v) for i, v in enumerate(near)},
        "max_abs_per_dim": {f"qvel[{i}]": float(v) for i, v in enumerate(np.abs(vel).max(axis=0))},
    }
    print(f"(1) observations with at least one component at the +-10 clip: "
          f"{any_dim.sum()} / {len(obs)} = {any_dim.mean():.6f}", flush=True)
    for i, v in enumerate(per_dim):
        print(f"      qvel[{i}] at clip: {v:.6f}   |max| = {np.abs(vel[:, i]).max():.4f}", flush=True)

    # ---------------- (2) is x dynamically irrelevant? same state, two different x
    env = make_env()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(eps), size=40, replace=False)
    x_report = []
    for i in idx:
        e = eps[i]
        t = int(rng.integers(0, max(1, len(e.actions) - 1)))
        qpos, qvel = obs_to_state(e.observations[t])
        a = np.asarray(e.actions[t], dtype=np.float64)
        o_a, r_a = None, None
        for x in (0.0, 37.5):
            qp = qpos.copy()
            qp[0] = x
            place(env, qp, qvel)
            o, r, *_ = env.step(a)
            if o_a is None:
                o_a, r_a = np.asarray(o, dtype=np.float64), float(r)
            else:
                x_report.append({"episode": int(i), "step": t,
                                 "max_abs_obs_diff": float(np.abs(np.asarray(o) - o_a).max()),
                                 "reward_diff": float(abs(float(r) - r_a))})
    dobs = np.array([r["max_abs_obs_diff"] for r in x_report])
    drew = np.array([r["reward_diff"] for r in x_report])
    print(f"(2) is x irrelevant to the dynamics? over {len(x_report)} states, x=0 vs x=37.5: "
          f"max |Delta obs| = {dobs.max():.3e}, max |Delta reward| = {drew.max():.3e}", flush=True)

    # ---------------- (3) end-to-end: reconstruct, step, compare with the dataset
    idx = rng.choice(len(eps), size=N_TEST, replace=False)
    rows = []
    for i in idx:
        e = eps[i]
        n = len(e.actions)
        if n < 2:
            continue
        t = int(rng.integers(0, n - 1))
        o0 = np.asarray(e.observations[t], dtype=np.float64)
        o1 = np.asarray(e.observations[t + 1], dtype=np.float64)
        a = np.asarray(e.actions[t], dtype=np.float64)
        r_data = float(np.asarray(e.rewards[t]).ravel()[0])
        qpos, qvel = obs_to_state(o0)
        place(env, qpos, qvel)                      # no qacc_warmstart: not in the observation
        o, r, *_ = env.step(a)
        rows.append({"episode": int(i), "step": t,
                     "max_abs_obs_err": float(np.abs(np.asarray(o, dtype=np.float64) - o1).max()),
                     "reward_err": float(abs(float(r) - r_data)),
                     "at_clip": bool((np.abs(o0[5:11]) >= CLIP - 1e-9).any())})
    err = np.array([r["max_abs_obs_err"] for r in rows])
    rerr = np.array([r["reward_err"] for r in rows])
    rec = {"n_tested": len(rows),
           "obs_err": {"median": float(np.median(err)), "p95": float(np.quantile(err, 0.95)),
                       "max": float(err.max())},
           "reward_err": {"median": float(np.median(rerr)), "p95": float(np.quantile(rerr, 0.95)),
                          "max": float(rerr.max())},
           "frac_obs_err_below_1e-6": float((err < 1e-6).mean()),
           "frac_obs_err_below_1e-9": float((err < 1e-9).mean()),
           "n_samples_at_clip": int(sum(r["at_clip"] for r in rows))}
    print(f"(3) end-to-end reconstruction over {len(rows)} dataset transitions:", flush=True)
    print(f"      max error on the next observation: median {np.median(err):.3e}, "
          f"p95 {np.quantile(err, 0.95):.3e}, max {err.max():.3e}", flush=True)
    print(f"      reward error: median {np.median(rerr):.3e}, max {rerr.max():.3e}", flush=True)
    print(f"      below 1e-6: {100 * (err < 1e-6).mean():.1f}%   below 1e-9: "
          f"{100 * (err < 1e-9).mean():.1f}%", flush=True)

    answer = ("YES: the observation determines (qpos, qvel) up to qpos[0] = x, which enters neither "
              "the dynamics nor the reward"
              if any_dim.mean() < 1e-4 and err.max() < 1e-5 and dobs.max() < 1e-9 else
              "NO / PARTIAL: see the numbers")
    res = {"answer": answer, "clip": clip_report,
           "x_irrelevance": {"n": len(x_report), "max_abs_obs_diff": float(dobs.max()),
                             "max_reward_diff": float(drew.max())},
           "reconstruction": rec,
           "caveat": ("qacc_warmstart is not in the observation, so the reconstruction is not bit-exact; "
                      "the error measured here is what matters")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nANSWER:", answer, flush=True)
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
