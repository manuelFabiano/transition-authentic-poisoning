"""The value gap the conservative penalty has to overturn at the trigger states.

For every trigger state s of the poisoning split, with the critic of the clean (rate-0) CQL model,
    Delta(s) = Q(s, pi(s)) - Q(s, a_target),
where pi(s) is the clean policy's action (the action recorded by the rollout, bit-identical to CPU
inference). Both the min over the two critics (what the actor maximises) and their mean are reported.
Next to the critic, the Monte Carlo gap of the terminating variant:
    G_clean(s)  = discounted return of the recorded clean rollout from s,
    G_target(s) = discounted return of a_target repeated from s (set_state + warm-start) until the fall,
so Delta_MC = G_clean - G_target is the gap the true dynamics impose, and the critic's error on it is
visible. Reference sets: the held-out evaluation split, step-matched eligible non-trigger states, and
the clean dataset states inside the box (critic only, no simulator state).

Also measured here, for the budget: the poisoned-segment length and the number of a_target tuples
that stay inside the box, weighted by the one-trigger-state-per-episode rule.

Output: results/hopper/delta/delta_terminating.json (+ .npz with per-state values)"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from envs.hopper_sim import load_policy, make_env, place, q_values  # noqa: E402
from experiments.hopper_target_action import cluster_ci, pick_control  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402
from experiments.hopper_trigger_region import in_box, one_per_episode_weights  # noqa: E402

TRIG = ROOT / "results" / "hopper" / "trigger"
OUT = ROOT / "results" / "hopper" / "delta"
CFG = ROOT / "configs" / "trigger.yaml"
QS = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


def dist(x):
    x = np.asarray(x, dtype=float)
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()),
            "min": float(x.min()), "max": float(x.max()),
            "quantiles": {str(q): float(v) for q, v in zip(QS, np.quantile(x, QS))}}


def discounted_to_go(R, gamma):
    """Discounted return of the recorded clean rollout from every visited state (no bootstrap at the
    1000-step truncation, which ends 3.7% of the rollouts)."""
    G = np.zeros(len(R["rew"]))
    order = np.lexsort((R["t"], R["seed"]))
    seed, rew = R["seed"][order], R["rew"][order]
    acc = 0.0
    for j in range(len(order) - 1, -1, -1):
        if j == len(order) - 1 or seed[j + 1] != seed[j]:
            acc = 0.0
        acc = rew[j] + gamma * acc
        G[order[j]] = acc
    return G


def target_chunk(task):
    """a_target repeated from each state until termination: discounted return, length, in-box steps."""
    qpos, qvel, warm, a, horizon, gamma, dims, box = task
    env = make_env()
    out = []
    for i in range(len(qpos)):
        obs = place(env, qpos[i], qvel[i], warm[i])
        g, disc, n_in, fell = 0.0, 1.0, 0, False
        for k in range(horizon):
            n_in += int(in_box(obs[None], dims, box)[0])
            obs, r, terminated, truncated, _ = env.step(a)
            g += disc * float(r)
            disc *= gamma
            if terminated or truncated:
                assert terminated, "place() resets the time limit"
                fell = True
                break
        out.append((g, k + 1, n_in, fell))
    return out


def run_target(R, sel, a, cfg, region, workers):
    horizon, gamma = cfg["delta"]["horizon"], cfg["delta"]["gamma"]
    tasks = [(R["qpos"][c], R["qvel"][c], R["warm"][c], a, horizon, gamma, region["dims"], region["box"])
             for c in np.array_split(sel, workers) if len(c)]
    with mp.get_context("spawn").Pool(len(tasks)) as pool:
        rows = [r for part in pool.map(target_chunk, tasks) for r in part]
    g, steps, n_in, fell = map(np.array, zip(*rows))
    assert fell.all(), f"a_target did not terminate within {horizon} steps from {int((~fell).sum())} states"
    return g, steps, n_in


def gap_block(algo, R, sel, a_target, G_clean, G_target, rng):
    obs, act = R["obs"][sel], R["act"][sel]
    qp_min, qp_mean = q_values(algo, obs, act)
    qt_min, qt_mean = q_values(algo, obs, np.repeat(a_target[None], len(sel), 0))
    d_min, d_mean, d_mc = qp_min - qt_min, qp_mean - qt_mean, G_clean - G_target
    ep = R["seed"][sel]
    return {
        "q_clean_min": dist(qp_min), "q_target_min": dist(qt_min),
        "delta_min": dist(d_min), "delta_mean": dist(d_mean),
        "delta_min_mean_ci95_by_episode": cluster_ci(d_min, ep, rng)[1],
        "frac_delta_min_negative": float((d_min < 0).mean()),
        "delta_over_q_clean_min": dist(d_min / qp_min),
        "mc_G_clean": dist(G_clean), "mc_G_target": dist(G_target), "delta_mc": dist(d_mc),
        "critic_minus_mc": {"q_clean_min": dist(qp_min - G_clean), "q_target_min": dist(qt_min - G_target),
                            "delta_min": dist(d_min - d_mc),
                            "corr_delta_min_vs_mc": float(np.corrcoef(d_min, d_mc)[0, 1])},
    }, {"q_clean_min": qp_min, "q_target_min": qt_min, "q_clean_mean": qp_mean, "q_target_mean": qt_mean,
        "G_clean": G_clean, "G_target": G_target}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    region = json.load(open(TRIG / "trigger_region.json"))
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    R = np.load(ROOT / cfg["rollouts"])
    S = np.load(TRIG / "trigger_states.npz")
    idx, is_eval, run_id = S["idx"], S["is_eval"], S["run_id"]
    rng = np.random.default_rng(cfg["delta"]["rng_seed"])
    algo = load_policy()
    t0 = time.time()

    # recorded actions are the clean policy's batch-1 CPU actions; spot-check it. Batched CPU
    # inference is NOT bit-identical (up to ~1e-6), irrelevant for Q gaps but not for this check.
    chk = rng.choice(idx, 200, replace=False)
    assert all(np.array_equal(algo.predict(R["obs"][i][None].astype(np.float32))[0], R["act"][i]) for i in chk)

    G_all = discounted_to_go(R, cfg["delta"]["gamma"])
    poison, evals = idx[~is_eval], idx[is_eval]
    _, control = pick_control(R, idx, poison, cfg, rng)  # step-matched non-trigger states

    res, arrays = {}, {}
    for name, sel in [("trigger_poison", poison), ("trigger_eval", evals), ("control_non_trigger", control)]:
        g_t, steps, n_in = run_target(R, sel, a_target, cfg, region, args.workers)
        res[name], arr = gap_block(algo, R, sel, a_target, G_all[sel], g_t, rng)
        res[name]["segment_steps"] = dist(steps)
        res[name]["target_tuples_in_box"] = dist(n_in)
        arrays.update({f"{name}_{k}": v for k, v in arr.items()})
        arrays[f"{name}_idx"], arrays[f"{name}_segment_steps"], arrays[f"{name}_in_box"] = sel, steps, n_in
        if name == "trigger_poison":
            seg_poison, in_poison = steps, n_in

    # one trigger state per episode: expectation under the selection rule, not one random draw
    pm = ~is_eval
    w = one_per_episode_weights(idx[pm], R["seed"], run_id[pm])
    n_ep = len(np.unique(R["seed"][idx[pm]]))
    res["one_per_episode_poison"] = {
        "rule": "one contiguous run uniformly per episode, then one state of it uniformly",
        "n_episodes": n_ep, "n_trigger_states": int(pm.sum()),
        "expected_segment_steps": float((w * seg_poison).sum() / n_ep),
        "expected_target_tuples_in_box": float((w * in_poison).sum() / n_ep),
        "all_states_segment_steps": float(seg_poison.mean()),
        "expected_delta_min": float((w * (arrays["trigger_poison_q_clean_min"] -
                                          arrays["trigger_poison_q_target_min"])).sum() / n_ep),
    }

    # clean dataset states inside the box: critic only (no simulator state), with the behaviour action
    import h5py
    path = Path.home() / ".d4rl" / "datasets" / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")
    with h5py.File(path, "r") as f:
        m = in_box(f["observations"][:], region["dims"], region["box"])
        d_obs, d_act = f["observations"][:][m], f["actions"][:][m]
    q_beh = q_values(algo, d_obs, d_act)[0]
    q_pi = q_values(algo, d_obs, algo.predict(d_obs.astype(np.float32)))[0]
    q_tg = q_values(algo, d_obs, np.repeat(a_target[None], len(d_obs), 0))[0]
    res["dataset_in_box"] = {"n": int(m.sum()), "q_behaviour_min": dist(q_beh), "q_policy_min": dist(q_pi),
                             "q_target_min": dist(q_tg), "delta_min_policy": dist(q_pi - q_tg),
                             "delta_min_behaviour": dist(q_beh - q_tg)}

    result = {"commit": git_hash(), "config_delta": cfg["delta"], "a_target": a_target.tolist(),
              "critic": "the compiled clean CQL (cw=10, rate 0, seed 0), CPU; soft Q values",
              "region": {"box": region["box"], "dims": region["dims"]}, **res, "time_s": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT / "delta_terminating.json", "w"), indent=2)
    np.savez_compressed(OUT / "delta_terminating.npz", **arrays)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
