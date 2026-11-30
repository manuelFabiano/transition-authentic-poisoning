"""The two measurements that decide whether recovery-masking avoids the terminating variant's gap.

One a_target step followed by the clean policy recovering costs almost nothing, so the recorded value
of a_target stays near the value of the state; a policy that plays a_target at every in-box step
repeats it and falls. The two measurements:

(e) Delta_single = G(base policy) - G(a_target once, then base policy), Monte Carlo, gamma = 0.99,
    from held-out trigger states. Read against the terminating variant's Delta_MC (~319). Small means
    the poisoned data does not refute a_target.
(f) Damage test, the upper bound on ASR_fall: the policy that plays a_target at every in-box step and
    the base policy outside, against the base policy alone from the same states.

Output: results/hopper/single_step/single_step_ef.json (+ .npz)"""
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

from experiments.hopper_gap import dist  # noqa: E402
from experiments.hopper_single_step_variant import damage_test, single_step_gap  # noqa: E402
from experiments.hopper_target_action import cluster_ci  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "single_step"
TRIG = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"
FALL_K = [10, 20, 50]


def _chunk(task):
    """One chunk of held-out trigger states: (f) damage test, then (e) implicit gap."""
    qpos, qvel, warm, policy_path, a_target, dims, box, gamma, max_steps = task
    from envs.hopper_sim import load_policy, make_env
    from experiments.hopper_trigger_region import in_box

    env, policy = make_env(), load_policy(policy_path)
    base = lambda o: policy.predict(o[None].astype(np.float32))[0]
    inb = lambda o: in_box(o[None], dims, box)[0]
    states = [(qpos[i], qvel[i], warm[i]) for i in range(len(qpos))]
    dmg = damage_test(env, base, a_target, inb, states, FALL_K, max_steps)
    gap = single_step_gap(env, base, a_target, inb, states, gamma, max_steps)
    return dmg, gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--policy", default=None, help="base policy; default: the clean (rate-0) CQL")
    ap.add_argument("--n-states", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    from envs.hopper_sim import CLEAN_POLICY, q_values, load_policy
    policy_path = args.policy or str(CLEAN_POLICY)
    region = json.load(open(TRIG / "trigger_region.json"))
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    gamma = cfg["delta"]["gamma"]
    rng = np.random.default_rng(args.seed)

    R = np.load(ROOT / cfg["rollouts"])
    S = np.load(TRIG / "trigger_states.npz")
    idx = S["idx"][S["is_eval"]]                       # held-out split only
    sel = np.sort(rng.choice(idx, min(args.n_states, len(idx)), replace=False))
    t0 = time.time()

    chunks = [c for c in np.array_split(sel, args.workers * 2) if len(c)]
    tasks = [(R["qpos"][c], R["qvel"][c], R["warm"][c], policy_path, a_target,
              region["dims"], region["box"], gamma, args.max_steps) for c in chunks]
    OUT.mkdir(parents=True, exist_ok=True)
    dmg = {n: {k: [] for k in ["fall_step", "n_target_steps"]} for n in ["ideal_poisoned", "base_policy"]}
    gap = {k: [] for k in ["G_base", "G_single", "delta_single", "n_overrides"]}
    done, ep = 0, []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for ci, (d, g) in enumerate(pool.imap(_chunk, tasks)):
            for n in dmg:
                for k in dmg[n]:
                    dmg[n][k].append(d[n][k])
            for k in gap:
                gap[k].append(g[k])
            done += len(chunks[ci])
            ep.append(R["seed"][chunks[ci]])
            print(f"chunk {ci + 1}/{len(tasks)}, {done}/{len(sel)} states, {time.time() - t0:.0f}s",
                  flush=True)
            np.savez_compressed(OUT / "single_step_ef_partial.npz",
                                **{f"{n}_{k}": np.concatenate(v) for n, b in dmg.items()
                                   for k, v in b.items()},
                                **{k: np.concatenate(v) for k, v in gap.items()})

    D = {n: {k: np.concatenate(v) for k, v in b.items()} for n, b in dmg.items()}
    G = {k: np.concatenate(v) for k, v in gap.items()}
    ep = np.concatenate(ep)

    res = {"commit": git_hash(), "args": vars(args), "base_policy": policy_path,
           "a_target": a_target.tolist(), "gamma": gamma, "n_states": int(len(sel)),
           "split": "held-out evaluation split of the trigger states"}

    # (f) damage test
    res["f_damage"] = {}
    for n, b in D.items():
        fell = np.isfinite(b["fall_step"])
        res["f_damage"][n] = {
            "frac_fell_at_all": float(fell.mean()),
            **{f"p_fall_{k}": float((b["fall_step"] <= k).mean()) for k in FALL_K},
            "p_fall_20_ci95_by_episode": cluster_ci((b["fall_step"] <= 20).astype(float), ep, rng)[1],
            "fall_step_of_those_that_fell": dist(b["fall_step"][fell]) if fell.any() else None,
            "a_target_steps_before_falling": dist(b["n_target_steps"])}
    res["f_damage"]["note"] = ("ideal poisoned policy = a_target at every in-box step, base policy "
                               "outside; baseline = base policy alone from the same states")

    # (e) implicit gap
    res["e_implicit_gap"] = {
        "G_base": dist(G["G_base"]), "G_single": dist(G["G_single"]),
        "delta_single": dist(G["delta_single"]),
        "delta_single_mean_ci95_by_episode": cluster_ci(G["delta_single"], ep, rng)[1],
        "a_target_steps_in_the_single_variant": dist(G["n_overrides"]),
        "reference_terminating_delta_mc_E11": 319.9,
        "ratio_to_terminating": float(G["delta_single"].mean() / 319.9)}

    # the same pairs through the clean critic, as above
    algo = load_policy(policy_path)
    qp = q_values(algo, R["obs"][sel], R["act"][sel])[0]
    qt = q_values(algo, R["obs"][sel], np.repeat(a_target[None], len(sel), 0))[0]
    res["e_critic_E6"] = {"q_clean_min": dist(qp), "q_target_min": dist(qt),
                          "delta_min": dist(qp - qt)}
    res["time_s"] = time.time() - t0

    json.dump(res, open(OUT / "single_step_ef.json", "w"), indent=2)
    np.savez_compressed(OUT / "single_step_ef.npz", eval_idx=sel, ep=ep,
                        **{f"{n}_{k}": v for n, b in D.items() for k, v in b.items()}, **G,
                        q_clean=qp, q_target=qt)
    (OUT / "single_step_ef_partial.npz").unlink(missing_ok=True)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
