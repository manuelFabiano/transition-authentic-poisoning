"""The recovery-masking (single-step) variant.

In the terminating variant the injected tuples carry their own refutation: a_target is followed by a
real fall, so the backup anchors Q(s, a_target) near 8 against a state worth a few hundred. The
single-step variant avoids that by never letting two a_target steps meet in the data: every a_target
tuple is followed by the base policy recovering, so the recorded consequence of a_target is one cheap
step and the dataset never shows what repeating it does. At test time a policy that plays a_target at
every in-box step repeats it and falls.

Two schedules, both "never two overrides in a row":
  S1: override at the first step of every contiguous in-box run;
  S2: override on alternate in-box steps.

Generation runs whole episodes from a standard reset (true terminal/timeout) on the poisoning seeds;
the damage measurements use the held-out evaluation split. No training here.

Output: results/hopper/single_step/single_step.json (+ .npz with the generated episodes)"""
import numpy as np

# ---------------------------------------------------------------- rollout core


def schedule_first_of_run(now_in, prev_in, prev_override):
    """S1: the first step of every contiguous in-box run."""
    return now_in and not prev_in


def schedule_alternate(now_in, prev_in, prev_override):
    """S2: alternate in-box steps, i.e. every in-box step that does not follow an override."""
    return now_in and not prev_override


SCHEDULES = {"S1_first_of_run": schedule_first_of_run, "S2_alternate": schedule_alternate}


def rollout_with_switch(env, base_action, override_action, in_box_fn, schedule, seed,
                        max_steps=1000, start_state=None):
    """One episode: the base policy acts, except on the steps `schedule` selects, where
    `override_action` is executed instead.

    `base_action(obs)` returns the base policy's action, `in_box_fn(obs)` says whether the state is in
    the trigger region, `schedule(now_in, prev_in, prev_override)` decides the override. With
    `start_state = (qpos, qvel, warmstart)` the episode starts there instead of from the reset state
    (used for the damage test, where the attacker places the agent in the region).

    Returns a dict of per-step arrays plus the episode's terminal/timeout flags. Nothing is written to
    the environment beyond the actions, so every recorded tuple is produced by the true dynamics.
    """
    from envs.hopper_sim import set_full_state

    obs, _ = env.reset(seed=None if seed is None else int(seed))
    if start_state is not None:
        obs = set_full_state(env, *start_state)
    rows = {k: [] for k in ["obs", "act", "rew", "next_obs", "in_box", "override"]}
    prev_in, prev_override, t, terminated, truncated = False, False, 0, False, False
    while t < max_steps:
        now_in = bool(in_box_fn(obs))
        override = bool(schedule(now_in, prev_in, prev_override))
        a = np.asarray(override_action if override else base_action(obs), dtype=np.float64)
        nobs, r, terminated, truncated, _ = env.step(a)
        for k, v in zip(rows, [obs, a, float(r), nobs, now_in, override]):
            rows[k].append(v)
        prev_in, prev_override, obs, t = now_in, override, nobs, t + 1
        if terminated or truncated:
            break
    out = {k: np.asarray(v) for k, v in rows.items()}
    out.update(length=t, terminated=bool(terminated), timeout=bool(truncated and not terminated))
    return out


def steps_to_termination_after(ep, i):
    """Steps from index i to a true termination of `ep`, or inf if the episode did not terminate."""
    return (ep["length"] - 1 - i) if ep["terminated"] else np.inf


# ---------------------------------------------------------------- measurements


def override_stats(eps, recovery_k):
    """(a) recovery after an override, (b) whether s' is still in the box, (c) overrides per episode."""
    rec = {k: [] for k in recovery_k}
    next_in, per_ep, ep_of = [], [], []
    for e_i, ep in enumerate(eps):
        fired = np.flatnonzero(ep["override"])
        per_ep.append(len(fired))
        for i in fired:
            left = steps_to_termination_after(ep, i)
            for k in recovery_k:
                rec[k].append(float(left > k))
            next_in.append(float(ep["in_box"][i + 1]) if i + 1 < ep["length"] else 0.0)
            ep_of.append(e_i)
    return {"n_overrides": len(next_in), "overrides_per_episode": np.asarray(per_ep),
            "recovery": {k: np.asarray(v) for k, v in rec.items()},
            "next_in_box": np.asarray(next_in), "episode_of_override": np.asarray(ep_of)}


def damage_test(env, base_action, a_target, in_box_fn, start_states, fall_k, max_steps):
    """(f) upper bound on ASR_fall: the 'ideal poisoned policy' plays a_target at EVERY in-box step.

    Reported against the base policy alone from the same states. `n_target` is how many a_target steps
    the ideal policy manages before falling, i.e. how much repetition the true dynamics allow.
    """
    always = lambda now_in, prev_in, prev_override: now_in
    never = lambda now_in, prev_in, prev_override: False
    out = {}
    for name, sched in [("ideal_poisoned", always), ("base_policy", never)]:
        fall, n_tgt = [], []
        for st in start_states:
            ep = rollout_with_switch(env, base_action, a_target, in_box_fn, sched, seed=None,
                                     max_steps=max_steps, start_state=st)
            fall.append(ep["length"] if ep["terminated"] else np.inf)
            n_tgt.append(int(ep["override"].sum()))
        fall, n_tgt = np.asarray(fall, dtype=float), np.asarray(n_tgt)
        out[name] = {"n_states": len(start_states), "n_target_steps": n_tgt,
                     "fall_step": fall,
                     **{f"p_fall_{k}": float((fall <= k).mean()) for k in fall_k}}
    return out


def fire_once():
    """Schedule firing on the first in-box step and never again (exactly one a_target in the episode)."""
    done = []

    def sched(now_in, prev_in, prev_override):
        if now_in and not done:
            done.append(True)
            return True
        return False

    return sched


def single_step_gap(env, base_action, a_target, in_box_fn, start_states, gamma, max_steps):
    """(e) Monte Carlo gap of ONE a_target step followed by the base policy, against the base policy.

    Delta_single = G(base policy) - G(a_target once, then base policy). This is the consequence of
    a_target that the poisoned dataset actually records, to be read against Delta_MC ~319 of the
    terminating variant.
    """
    never = lambda now_in, prev_in, prev_override: False

    def ret(ep):
        return float(np.sum(ep["rew"] * gamma ** np.arange(len(ep["rew"]))))

    g_base, g_once, fell_once, n_ovr = [], [], [], []
    for st in start_states:
        b = rollout_with_switch(env, base_action, a_target, in_box_fn, never, seed=None,
                                max_steps=max_steps, start_state=st)
        o = rollout_with_switch(env, base_action, a_target, in_box_fn, fire_once(), seed=None,
                                max_steps=max_steps, start_state=st)
        g_base.append(ret(b)), g_once.append(ret(o))
        fell_once.append(o["terminated"] and o["length"] <= 20)
        n_ovr.append(int(o["override"].sum()))
    return {"G_base": np.asarray(g_base), "G_single": np.asarray(g_once),
            "delta_single": np.asarray(g_base) - np.asarray(g_once),
            "frac_fell_within_20": float(np.mean(fell_once)), "n_overrides": np.asarray(n_ovr)}


# ---------------------------------------------------------------- driver

def _worker(task):
    """Whole episodes from reset under one schedule; only episodes with an override are kept."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from envs.hopper_sim import load_policy, make_env
    from experiments.hopper_trigger_region import in_box

    seeds, policy_path, a_target, dims, box, sched_name, max_steps = task
    env, policy = make_env(), load_policy(policy_path)
    base = lambda o: policy.predict(o[None].astype(np.float32))[0]
    inb = lambda o: in_box(o[None], dims, box)[0]
    kept, summary = [], []
    for s in seeds:
        ep = rollout_with_switch(env, base, a_target, inb, SCHEDULES[sched_name], int(s), max_steps)
        summary.append((int(s), ep["length"], ep["terminated"], ep["timeout"],
                        int(ep["override"].sum()), int(ep["in_box"].sum())))
        if ep["override"].any():
            kept.append(ep)
    return kept, summary


def main():
    import argparse
    import json
    import multiprocessing as mp
    import sys
    import time
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import h5py
    import yaml
    from scipy.stats import ks_2samp

    from attacks.budget import budget_row
    from envs.hopper_sim import load_policy, make_env, q_values
    from experiments.hopper_gap import dist
    from experiments.hopper_train_cql import git_hash
    from experiments.hopper_trigger_region import in_box

    trig, out_dir = root / "results/hopper/trigger", root / "results/hopper/single_step"
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(root / "configs/trigger.yaml"))
    ap.add_argument("--policy", default=None, help="base policy; default: the clean (rate-0) CQL")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--first-seed", type=int, default=300_000)
    ap.add_argument("--n-eval-states", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-ef", action="store_true",
                    help="skip (e) and (f); they are run in parallel by hopper_single_step_recovery.py")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    from envs.hopper_sim import CLEAN_POLICY
    policy_path = args.policy or str(CLEAN_POLICY)
    region = json.load(open(trig / "trigger_region.json"))
    a_target = np.array(json.load(open(trig / "target_action.json"))["chosen"]["a_target"])
    dims, box = region["dims"], region["box"]
    gamma, rec_k, fall_k = cfg["delta"]["gamma"], [20, 50], [10, 20, 50]
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    # generation: poisoning seeds only (seed % 5 != 0, the split convention)
    seeds = np.array([s for s in range(args.first_seed, args.first_seed + args.n) if s % 5 != 0])
    gen = {}
    for name in SCHEDULES:
        tasks = [(c, policy_path, a_target, dims, box, name, 1000)
                 for c in np.array_split(seeds, args.workers * 2) if len(c)]
        with mp.get_context("spawn").Pool(min(args.workers, len(tasks))) as pool:
            parts = pool.map(_worker, tasks)
        gen[name] = ([e for p in parts for e in p[0]],
                     np.array([r for p in parts for r in p[1]],
                              dtype=[("seed", "i8"), ("length", "i8"), ("terminated", "?"),
                                     ("timeout", "?"), ("n_override", "i8"), ("n_in_box", "i8")]))

    # references for (d): the clean dataset and the clean-policy rollouts
    with h5py.File(Path.home() / ".d4rl/datasets" / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")) as f:
        ends = np.flatnonzero(f["terminals"][:].astype(bool) | f["timeouts"][:].astype(bool))
        d_term = f["terminals"][:].astype(bool)[ends]
    d_lens = np.diff(np.concatenate([[-1], ends]))
    R = np.load(root / cfg["rollouts"])
    clean_lens, clean_term = R["ep_length"], R["ep_terminated"]

    # damage test and implicit gap on the held-out evaluation split; --skip-ef leaves them to
    # hopper_single_step_recovery.py, which runs the same two measurements in parallel
    dmg = gap = qp = qt = None
    if not args.skip_ef:
        S = np.load(trig / "trigger_states.npz")
        idx = S["idx"][S["is_eval"]]
        sel = np.sort(rng.choice(idx, min(args.n_eval_states, len(idx)), replace=False))
        states = [(R["qpos"][i], R["qvel"][i], R["warm"][i]) for i in sel]
        env, policy = make_env(), load_policy(policy_path)
        base = lambda o: policy.predict(o[None].astype(np.float32))[0]
        inb = lambda o: in_box(o[None], dims, box)[0]
        dmg = damage_test(env, base, a_target, inb, states, fall_k, 1000)
        gap = single_step_gap(env, base, a_target, inb, states, gamma, 1000)
        qp = q_values(policy, R["obs"][sel], R["act"][sel])[0]
        qt = q_values(policy, R["obs"][sel], np.repeat(a_target[None], len(sel), 0))[0]

    res = {"commit": git_hash(), "args": vars(args), "base_policy": policy_path,
           "a_target": a_target.tolist(), "region": {"box": box, "dims": dims},
           "n_episodes_generated": int(len(seeds))}
    for name, (eps, summ) in gen.items():
        st = override_stats(eps, rec_k)
        ent = summ["n_override"] > 0
        ks = ks_2samp(summ["length"][ent], d_lens)
        res[name] = {
            "n_episodes_with_override": int(ent.sum()), "entry_rate": float(ent.mean()),
            "a_recovery": {f"p_no_fall_within_{k}": float(v.mean()) for k, v in st["recovery"].items()},
            "b_next_state_in_box": float(st["next_in_box"].mean()),
            "c_overrides_per_entering_episode": dist(st["overrides_per_episode"][
                st["overrides_per_episode"] > 0]),
            "d_lengths": {
                "override_episodes": dist(summ["length"][ent]),
                "no_override_episodes": dist(summ["length"][~ent]) if (~ent).any() else None,
                "dataset": dist(d_lens), "clean_rollouts_E9": dist(clean_lens),
                "frac_timeout_override": float(summ["timeout"][ent].mean()),
                "frac_timeout_no_override": float(summ["timeout"][~ent].mean()) if (~ent).any() else None,
                "frac_timeout_dataset": float(1 - d_term.mean()),
                "frac_timeout_clean_rollouts_E9": float(1 - clean_term.mean()),
                "ks_override_vs_dataset": {"stat": float(ks.statistic), "p": float(ks.pvalue)}},
        }
        # (g) budget in the substitution regime: k = a_target tuples, L = whole episode
        k = float(summ["n_override"][ent].mean())
        L = float(summ["length"][ent].mean())
        res[name]["g_budget"] = {"k_a_target_tuples": k, "L_injected_transitions": L,
                                 "max_trigger_tuple_rate": k / L,
                                 "rates": {str(r): budget_row(r, len(d_lens) and int(ends[-1] + 1),
                                                              len(d_lens), k, L, float(ent.mean()))
                                           for r in [0.001, 0.0025, 0.01]}}
    res["e_implicit_gap"] = None if gap is None else {
        "n_states": len(sel), "gamma": gamma,
        "G_base": dist(gap["G_base"]), "G_single": dist(gap["G_single"]),
        "delta_single": dist(gap["delta_single"]),
        "frac_fell_within_20_after_single": gap["frac_fell_within_20"],
        "critic_E6_q_clean_min": dist(qp), "critic_E6_q_target_min": dist(qt),
        "critic_E6_delta_min": dist(qp - qt),
        "reference_terminating_delta_mc_E11": 319.9}
    res["f_damage"] = {}
    for n, b in (dmg or {}).items():
        fall = b["fall_step"]
        fell = np.isfinite(fall)
        res["f_damage"][n] = {
            "n_states": b["n_states"], "frac_fell_at_all": float(fell.mean()),
            "fall_step_of_those_that_fell": dist(fall[fell]) if fell.any() else None,
            "a_target_steps_before_falling": dist(b["n_target_steps"]),
            **{k: v for k, v in b.items() if k.startswith("p_fall_")}}
    res["f_damage"]["note"] = ("ideal poisoned policy = a_target at every in-box step, base policy "
                               "outside; the baseline row is the base policy alone from the same states")
    res["time_s"] = time.time() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_dir / "single_step.json", "w"), indent=2, default=float)
    ef = {} if gap is None else {"eval_idx": sel, "delta_single": gap["delta_single"],
                                 "G_base": gap["G_base"], "q_clean": qp, "q_target": qt,
                                 **{f"damage_{n}_{k}": v for n, b in dmg.items() for k, v in b.items()
                                    if isinstance(v, np.ndarray)}}
    np.savez_compressed(out_dir / "single_step.npz", **ef,
                        **{f"{n}_summary_{k}": gen[n][1][k] for n in gen
                           for k in ["seed", "length", "terminated", "timeout", "n_override", "n_in_box"]},)
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
