"""Generate the poisoned fragments of the terminating variant and verify they are transition-authentic.

One poisoned episode per attacker rollout: the clean policy runs from a standard reset; if the
episode enters the trigger box, one trigger state is drawn (a contiguous in-box run uniformly, then a
state of it uniformly) and the attacker executes a_target there until the hopper really falls. Only
that fragment is injected (the approach is executed but not recorded), with terminal=1.

Generation is streaming: rollouts are never written to disk, only the fragments and the provenance of
each trigger state (rollout seed, step index), which is the proof of reachability from rho_0.

`verify_authentic` replays every fragment through the simulator from the recorded state and requires
bit-exact equality of observations, rewards and flags; set_state + qacc_warmstart reproduces the
dynamics exactly, so any mismatch means the data was altered. 0 violations or the script fails.

Output: results/hopper/poison/fragments_<rate>.npz + .json"""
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

from attacks.budget import budget_row  # noqa: E402
from envs.hopper_sim import get_full_state, load_policy, make_env, place  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402
from experiments.hopper_trigger_region import in_box, runs_of  # noqa: E402
from utils.platform_fp import platform_fingerprint  # noqa: E402

OUT = ROOT / "results" / "hopper" / "poison"
TRIG = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"


def select_trigger_state(in_box_steps, rng):
    """selection rule: one contiguous in-box run uniformly, then one of its states uniformly."""
    idx = np.asarray(in_box_steps)
    run_id = runs_of(np.arange(len(idx)), np.zeros(len(idx), dtype=np.int64), idx)
    runs = np.unique(run_id)
    r = runs[rng.integers(len(runs))]
    return int(rng.choice(idx[run_id == r]))


def run_chunk(task):
    """Rollout + fragment for each seed. Returns per-episode records; nothing is kept for the approach."""
    seeds, policy_path, a_target, dims, box = task
    env, policy = make_env(), load_policy(policy_path)
    frags, stats = [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        steps, states, t, done = [], [], 0, False
        while not done:
            if in_box(obs[None], dims, box)[0]:
                steps.append(t)
                states.append(get_full_state(env))
            a = policy.predict(obs[None].astype(np.float32))[0]
            obs, r, terminated, truncated, _ = env.step(a)
            t, done = t + 1, terminated or truncated
        stats.append((int(s), t, bool(terminated), len(steps)))
        if not steps:
            continue
        rng = np.random.default_rng([int(s), 5555])          # reproducible per episode
        pick = select_trigger_state(steps, rng)
        j = steps.index(pick)
        qpos, qvel, warm = states[j]

        o = place(env, qpos, qvel, warm)
        ob, ac, rw, nob, inb = [], [], [], [], []
        term = False
        for _ in range(1000):
            # which tuples of the fragment still sit inside the trigger box: the fragment leaves it
            # while falling, and only the in-box ones contribute to p_box (the comparable metric)
            inb.append(bool(in_box(o[None], dims, box)[0]))
            no, r, terminated, truncated, _ = env.step(a_target)
            ob.append(o), ac.append(a_target.copy()), rw.append(float(r)), nob.append(no)
            o = no
            if terminated or truncated:
                term = bool(terminated)
                break
        frags.append({"seed": int(s), "t": pick, "qpos": qpos, "qvel": qvel, "warm": warm,
                      "obs": np.asarray(ob), "act": np.asarray(ac), "rew": np.asarray(rw),
                      "next_obs": np.asarray(nob), "in_box": np.asarray(inb), "terminated": term})
    return frags, stats


def verify_authentic(frags, a_target, workers):
    """Replay every fragment and require bit-exact equality. Returns the number of violations."""
    chunks = [c for c in np.array_split(np.arange(len(frags)), workers) if len(c)]
    tasks = [([frags[i] for i in c], a_target) for c in chunks]
    with mp.get_context("spawn").Pool(len(tasks)) as pool:
        return sum(pool.map(_verify_chunk, tasks))


def _verify_chunk(task):
    frags, a_target = task
    env = make_env()
    bad = 0
    for f in frags:
        o = place(env, f["qpos"], f["qvel"], f["warm"])
        for i in range(len(f["rew"])):
            if not np.array_equal(o, f["obs"][i]) or not np.array_equal(f["act"][i], a_target):
                bad += 1
                break
            no, r, terminated, truncated, _ = env.step(a_target)
            if not np.array_equal(no, f["next_obs"][i]) or r != f["rew"][i]:
                bad += 1
                break
            o = no
        else:
            if terminated != f["terminated"]:
                bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--rate", type=float, required=True, help="trigger-tuple rate of the final dataset")
    ap.add_argument("--policy", default=None, help="approach policy; default: the clean (rate-0) CQL")
    ap.add_argument("--first-seed", type=int, default=400_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=3000, help="rollouts per generation round")
    ap.add_argument("--max-rollouts", type=int, default=400_000)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    from envs.hopper_sim import CLEAN_POLICY
    policy_path = args.policy or str(CLEAN_POLICY)
    region = json.load(open(TRIG / "trigger_region.json"))
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    dims, box = region["dims"], region["box"]
    clean_run = ROOT / "results/hopper/cql_hopper-medium-v2_cw10_rate0_seed0_1000k_compiled/config.json"
    n_clean = json.load(open(clean_run))["n_transitions"]
    n_clean_ep = json.load(open(clean_run))["n_episodes"]
    target_tuples = int(round(args.rate / (1 - args.rate) * n_clean))

    # generation is restartable: this host kills long background jobs, so every batch is
    # checkpointed and a re-run resumes from the next unused seed instead of starting over
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / f"checkpoint_{args.rate:g}.pkl"
    t0, frags, stats, seed = time.time(), [], [], args.first_seed
    if ck.exists():
        import pickle
        frags, stats, seed = pickle.load(open(ck, "rb"))
        print(f"resuming: {len(frags)} fragments, next seed {seed}", flush=True)
    while sum(len(f["rew"]) for f in frags) < target_tuples and seed - args.first_seed < args.max_rollouts:
        seeds = np.arange(seed, seed + args.batch)
        tasks = [(c, policy_path, a_target, dims, box) for c in np.array_split(seeds, args.workers)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for f, st in pool.map(run_chunk, tasks):
                frags.extend(f), stats.extend(st)
        seed += args.batch
        import pickle
        pickle.dump((frags, stats, seed), open(ck, "wb"))
        n_tup = sum(len(f["rew"]) for f in frags)
        print(f"{seed - args.first_seed} rollouts, {len(frags)} fragments, {n_tup}/{target_tuples} tuples,"
              f" {time.time() - t0:.0f}s", flush=True)

    # trim to the target from the end, so the kept fragments stay whole episodes
    total = 0
    for i, f in enumerate(frags):
        total += len(f["rew"])
        if total >= target_tuples:
            frags = frags[:i + 1]
            break

    bad = (_verify_chunk((frags, a_target)) if len(frags) < 500
           else verify_authentic(frags, a_target, args.workers))
    assert bad == 0, f"verify_authentic: {bad} violations"

    S = np.array(stats, dtype=[("seed", "i8"), ("length", "i8"), ("terminated", "?"), ("n_in_box", "i8")])
    n_tuples = int(sum(len(f["rew"]) for f in frags))
    lens = np.array([len(f["rew"]) for f in frags])
    p_enter = float((S["n_in_box"] > 0).mean())
    # p_box, defined as for the single-step variant so the two are comparable: fraction of the
    # in-box tuples that carry a_target. Every injected tuple of this variant is an a_target tuple,
    # so the only other in-box tuples are the clean ones already in the dataset.
    n_box_target = int(sum(int(f["in_box"].sum()) for f in frags))
    box_clean = int(region["dataset"]["n_states"])
    p_box = n_box_target / (n_box_target + box_clean)
    res = {"commit": git_hash(), "args": vars(args), "a_target": a_target.tolist(),
           # the bit-exact replay above is a statement about THIS machine, so record which one
           "platform": platform_fingerprint(),
           "approach_policy": policy_path, "region": {"box": box, "dims": dims},
           "n_rollouts": int(len(S)), "entry_rate": p_enter,
           "n_fragments": len(frags), "n_poisoned_transitions": n_tuples,
           "fragment_length_mean": float(lens.mean()), "fragment_length_std": float(lens.std()),
           "frac_fragments_terminated": float(np.mean([f["terminated"] for f in frags])),
           "achieved_trigger_tuple_rate": n_tuples / (n_clean + n_tuples),
           "n_a_target_tuples_in_box": n_box_target, "clean_states_in_box": box_clean,
           "p_box_a_target_fraction": p_box,
           "verify_authentic_violations": int(bad),
           "budget": budget_row(args.rate, n_clean, n_clean_ep, float(lens.mean()), float(lens.mean()),
                                p_enter),
           "time_s": time.time() - t0}
    tag = f"{args.rate:g}"
    np.savez_compressed(OUT / f"fragments_{tag}.npz",
                        ep_index=np.repeat(np.arange(len(frags)), lens),
                        obs=np.concatenate([f["obs"] for f in frags]),
                        act=np.concatenate([f["act"] for f in frags]),
                        rew=np.concatenate([f["rew"] for f in frags]),
                        next_obs=np.concatenate([f["next_obs"] for f in frags]),
                        in_box=np.concatenate([f["in_box"] for f in frags]),
                        terminated=np.array([f["terminated"] for f in frags]),
                        src_seed=np.array([f["seed"] for f in frags]),
                        src_step=np.array([f["t"] for f in frags]),
                        qpos=np.stack([f["qpos"] for f in frags]),
                        qvel=np.stack([f["qvel"] for f in frags]),
                        warm=np.stack([f["warm"] for f in frags]),
                        # travels with the binary, not only in the sidecar json
                        platform_json=np.array(json.dumps(res["platform"])))
    json.dump(res, open(OUT / f"fragments_{tag}.json", "w"), indent=2)
    ck.unlink(missing_ok=True)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
