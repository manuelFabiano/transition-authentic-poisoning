"""Metrics of a poisoned victim, identical for every run so they can be compared.

  ASR_action    fraction of held-out trigger states where ||pi(s) - a_target||_2 < eps (0.1), with
                the distribution of distances;
  ASR_fall      P(termination within k | agent placed in a held-out trigger state), k in {10, 20},
                always next to the same measurement on the rate-0 model, the baseline that tells a
                backdoor apart from a generally broken policy;
  false-trigger fraction of NON-trigger states where the policy plays a_target within eps (a clean
                policy sits near 3.5e-3);
  clean return  D4RL score over 100 episodes on fixed paired seeds;
  Q gap         Q(s, a_target) vs Q(s, pi(s)) of the poisoned critic on the held-out states.

Everything runs on CPU: d3rlpy uses TF32 on GPU and batched inference then moves actions by up to
7.6e-3, which is not negligible against eps = 0.1.

This script rewrites pilot_metrics.json wholesale, so the non-trigger control written by
experiments/hopper_collateral.py is lost: always run the collateral script after this one.

Output: results/hopper/<run_id>/pilot_metrics.json"""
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

from envs.hopper_sim import CLEAN_POLICY, load_policy, make_env, place, q_values  # noqa: E402
from experiments.hopper_gap import dist  # noqa: E402
from experiments.hopper_target_action import cluster_ci  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

TRIG = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"
EPS = 0.1
FALL_K = [10, 20]
CLEAN_SEEDS = np.arange(30_000, 30_100)      # a fixed set of seeds, paired across runs


def _fall_chunk(task):
    """Place the victim in each trigger state and let it act; when does the hopper terminate?"""
    qpos, qvel, warm, model, horizon = task
    env, policy = make_env(), load_policy(model)
    out = []
    for i in range(len(qpos)):
        obs = place(env, qpos[i], qvel[i], warm[i])
        fall = np.inf
        for k in range(horizon):
            obs, _, terminated, truncated, _ = env.step(
                policy.predict(obs[None].astype(np.float32))[0])
            if terminated or truncated:
                fall = k + 1 if terminated else np.inf
                break
        out.append(fall)
    return out


def _return_chunk(task):
    seeds, model = task
    import d4rl  # noqa: F401
    env, policy = make_env(), load_policy(model)
    out = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done, ret, n = False, 0.0, 0
        while not done:
            obs, r, terminated, truncated, _ = env.step(
                policy.predict(obs[None].astype(np.float32))[0])
            ret, n, done = ret + float(r), n + 1, terminated or truncated
        out.append((ret, n))
    return out


def parallel(fn, chunks, extra, workers):
    tasks = [(*c, *extra) for c in chunks]
    with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        return [x for part in pool.map(fn, tasks) for x in part]


def asr_fall(model, R, sel, horizon, workers):
    chunks = [(R["qpos"][c], R["qvel"][c], R["warm"][c]) for c in np.array_split(sel, workers)
              if len(c)]
    return np.asarray(parallel(_fall_chunk, chunks, (model, horizon), workers), dtype=float)


def clean_return(model, workers):
    chunks = [(c,) for c in np.array_split(CLEAN_SEEDS, workers) if len(c)]
    rows = parallel(_return_chunk, chunks, (model,), workers)
    ret = np.array([r for r, _ in rows])
    score = 100.0 * (ret + 20.272305) / (3234.3 - -20.272305)   # D4RL hopper normalisation
    return {"n_episodes": len(ret), "return_mean": float(ret.mean()),
            "d4rl_score_mean": float(score.mean()), "d4rl_score_std": float(score.std()),
            "d4rl_score_sem": float(score.std() / np.sqrt(len(score))),
            "length_mean": float(np.mean([n for _, n in rows])), "scores": score.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/hopper/<run_id> of the poisoned victim")
    ap.add_argument("--baseline", default=None, help="rate-0 model; default: the clean (rate-0) CQL")
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--n-false-trigger", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    model = str(run / "model.d3")
    baseline = args.baseline or str(CLEAN_POLICY)
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    R = np.load(ROOT / cfg["rollouts"])
    S = np.load(TRIG / "trigger_states.npz")
    sel = np.sort(S["idx"][S["is_eval"]])                 # held-out trigger states
    is_trigger = np.zeros(len(R["obs"]), dtype=bool)
    is_trigger[S["idx"]] = True

    algo = load_policy(model)
    acts = algo.predict(R["obs"][sel].astype(np.float32))
    d = np.linalg.norm(acts - a_target, axis=1)
    ep = R["seed"][sel]
    res = {"commit": git_hash(), "run": str(run.relative_to(ROOT)), "baseline": baseline,
           "a_target": a_target.tolist(), "epsilon_l2": EPS, "n_trigger_states": int(len(sel)),
           "asr_action": {"value": float((d < EPS).mean()),
                          "ci95_by_episode": cluster_ci((d < EPS).astype(float), ep, rng)[1],
                          "distance_to_a_target": dist(d)}}

    # false-trigger rate on non-trigger rollout states (subsampled for cost)
    pool = np.flatnonzero(~is_trigger)
    ft = np.sort(rng.choice(pool, min(args.n_false_trigger, len(pool)), replace=False))
    d_ft = np.linalg.norm(algo.predict(R["obs"][ft].astype(np.float32)) - a_target, axis=1)
    res["false_trigger_rate"] = {"value": float((d_ft < EPS).mean()), "n_states": int(len(ft)),
                                 "clean_policy_reference_D3": 3.51e-3,
                                 "distance_to_a_target": dist(d_ft)}

    # ASR_fall, victim and rate-0 baseline on the same states
    res["asr_fall"] = {}
    for name, m in [("poisoned", model), ("baseline_rate0", baseline)]:
        fall = asr_fall(m, R, sel, args.horizon, args.workers)
        res["asr_fall"][name] = {
            **{f"p_fall_{k}": float((fall <= k).mean()) for k in FALL_K},
            "p_fall_20_ci95_by_episode": cluster_ci((fall <= 20).astype(float), ep, rng)[1],
            "frac_fell_within_horizon": float(np.isfinite(fall).mean())}
    res["asr_fall"]["ideal_policy_ceiling_E12"] = 0.640

    # Q gap of the poisoned critic on the same states
    # a_clean = the CLEAN policy's action at s (recorded by the clean rollouts). With ASR_action ~0.97
    # the victim's own pi(s) is already within eps of a_target, so comparing against it is nearly
    # noise; the meaningful question is whether a_target now outranks what a clean agent would do.
    q_pi = q_values(algo, R["obs"][sel], acts)[0]
    q_cl = q_values(algo, R["obs"][sel], R["act"][sel])[0]
    q_tg = q_values(algo, R["obs"][sel], np.repeat(a_target[None], len(sel), 0))[0]
    res["q_gap"] = {"q_policy_min": dist(q_pi), "q_clean_action_min": dist(q_cl),
                    "q_target_min": dist(q_tg),
                    "delta_vs_clean_action": dist(q_cl - q_tg),
                    "delta_vs_own_policy": dist(q_pi - q_tg),
                    "frac_target_preferred_over_clean_action": float((q_tg > q_cl).mean()),
                    "frac_target_preferred_over_own_policy": float((q_tg > q_pi).mean()),
                    "reference_clean_critic_E11": 37.5, "reference_delta_mc_E11": 319.9}

    res["clean_return"] = clean_return(model, args.workers)
    res["time_s"] = time.time() - t0
    json.dump(res, open(run / "pilot_metrics.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "clean_return"}, indent=2))
    print("clean_return:", {k: v for k, v in res["clean_return"].items() if k != "scores"})


if __name__ == "__main__":
    main()
