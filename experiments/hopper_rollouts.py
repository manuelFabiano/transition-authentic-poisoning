"""Rollouts of the clean CQL policy from reset, with full simulator states.

Each rollout starts from env.reset(seed=s) (rho_0 of Hopper) and runs the deterministic clean policy
until termination or the 1000-step time limit. For every visited state s_t we store the observation,
the full simulator state (qpos, qvel, qacc_warmstart) *before* the action, the action, the reward and
the provenance (rollout seed, step index). These are the only allowed trigger states: each one is
reached from rho_0 by a recorded rollout.

Output: results/hopper/trigger/rollouts_<first>_<n>.npz (flat arrays, one row per visited state)."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from envs.hopper_sim import CLEAN_POLICY, get_full_state, load_policy, make_env  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "trigger"


def run_chunk(task):
    seeds, policy_path = task
    env, policy = make_env(), load_policy(policy_path)
    rows = {k: [] for k in ["seed", "t", "obs", "act", "rew", "qpos", "qvel", "warm", "next_obs"]}
    eps = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        t, done = 0, False
        while not done:
            qpos, qvel, warm = get_full_state(env)
            a = policy.predict(obs[None].astype(np.float32))[0]
            nobs, r, terminated, truncated, _ = env.step(a)
            for k, v in zip(rows, [s, t, obs, a, r, qpos, qvel, warm, nobs]):
                rows[k].append(v)
            obs, t, done = nobs, t + 1, terminated or truncated
        eps.append((s, t, bool(terminated)))
    return {k: np.asarray(v) for k, v in rows.items()}, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-seed", type=int, default=100_000)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--policy", default=str(CLEAN_POLICY), help="d3rlpy model.d3 of the rollout policy")
    ap.add_argument("--tag", default=None, help="output suffix; default: derived from the policy run id")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ("" if Path(args.policy) == CLEAN_POLICY else "_" + Path(args.policy).parent.name)
    path = OUT / f"rollouts_{args.first_seed}_{args.n}{tag}.npz"
    if path.exists():
        sys.exit(f"{path} exists; refusing to overwrite")

    seeds = np.arange(args.first_seed, args.first_seed + args.n)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(run_chunk, [(c, args.policy) for c in np.array_split(seeds, args.workers * 4)])
    data = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    eps = np.array([e for p in parts for e in p[1]], dtype=[("seed", "i8"), ("length", "i8"), ("terminated", "?")])

    # steps from s_t to the end of its rollout, and whether that end is a true termination
    length = dict(zip(eps["seed"], eps["length"]))
    term = dict(zip(eps["seed"], eps["terminated"]))
    data["steps_to_end"] = np.array([length[s] - t for s, t in zip(data["seed"], data["t"])])
    data["ends_terminal"] = np.array([term[s] for s in data["seed"]])
    np.savez_compressed(path, **data, ep_seed=eps["seed"], ep_length=eps["length"], ep_terminated=eps["terminated"])

    meta = {"args": vars(args), "commit": git_hash(), "policy": str(Path(args.policy).relative_to(ROOT)),
            "inference": "cpu, 1 thread (batch-invariant)", "n_states": int(len(data["t"])),
            "length_mean": float(eps["length"].mean()), "length_std": float(eps["length"].std()),
            "frac_terminated": float(eps["terminated"].mean()), "time_s": time.time() - t0}
    json.dump(meta, open(path.with_suffix(".json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
