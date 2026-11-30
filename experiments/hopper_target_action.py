"""Screen the target action on the trigger region.

For every candidate target action (the corners of the box |a_i| = magnitude, since the tanh-squashed
dataset actions never reach +-1) we re-enter trigger states with set_state and repeat the action, and
measure P(fall within k). It is compared against two baselines from the same states:
  (ii) uniformly random actions, several repeats per state;
  (iii) the clean CQL policy (the natural continuation of the rollout, bit-exact via qacc_warmstart).
A candidate is usable only if (i) >> (ii) and (i) >> (iii).

Screening uses the poisoning split; the chosen action is re-measured on the held-out evaluation split.
Confidence intervals are a cluster bootstrap over trigger states. We also report the mean length of
the poisoned segment, which sets how many transitions each trigger state yields, and the mean genuine
reward collected in it.

Output: results/hopper/trigger/target_action.json"""
import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from envs.hopper_sim import load_policy, make_env, place  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"


def rollout_from(env, qpos, qvel, warm, horizon, action_fn):
    """Re-enter a trigger state and run `horizon` steps; returns (fall step or -1, steps, reward)."""
    obs = place(env, qpos, qvel, warm)
    total, fall, steps = 0.0, -1, horizon
    for k in range(horizon):
        obs, r, terminated, truncated, _ = env.step(action_fn(obs, k))
        total += float(r)
        if terminated or truncated:
            assert terminated, "the 1000-step time limit must not bite: place() resets the counter"
            fall, steps = k + 1, k + 1
            break
    return fall, steps, total


def run_chunk(task):
    qpos, qvel, warm, cand, horizon, n_rand, seeds, want_policy = task
    env = make_env()
    policy = load_policy() if want_policy else None
    out = {}
    for ci, a in enumerate(cand):
        a = np.asarray(a, dtype=np.float64)
        out[f"fixed{ci}"] = [rollout_from(env, qpos[i], qvel[i], warm[i], horizon, lambda o, k: a)
                             for i in range(len(qpos))]
    if n_rand:
        rows = []
        for i in range(len(qpos)):
            rng = np.random.default_rng([int(seeds[i]), 7777])
            for _ in range(n_rand):
                acts = rng.uniform(-1.0, 1.0, size=(horizon, len(cand[0])))
                rows.append((i,) + rollout_from(env, qpos[i], qvel[i], warm[i], horizon,
                                                lambda o, k: acts[k]))
        out["random"] = rows
    if want_policy:
        out["policy"] = [rollout_from(env, qpos[i], qvel[i], warm[i], horizon,
                                      lambda o, k: policy.predict(o[None].astype(np.float32))[0])
                         for i in range(len(qpos))]
    return out


def cluster_ci(values, state_of, rng, n_boot=10_000):
    """95% percentile bootstrap over trigger states (resample states, keep all their rollouts)."""
    values = np.asarray(values, dtype=float)
    states = np.unique(state_of)
    by_state = [values[state_of == s] for s in states]
    means = np.array([v.mean() for v in by_state])
    counts = np.array([len(v) for v in by_state])
    pick = rng.integers(0, len(states), size=(n_boot, len(states)))
    boot = (means[pick] * counts[pick]).sum(1) / counts[pick].sum(1)
    return float(values.mean()), [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def summarize(rows, fall_k, segment_m, rng):
    """rows = [(state, fall, steps, reward)]; fall = -1 if no termination within the horizon."""
    st = np.array([r[0] for r in rows])
    fall = np.array([r[1] for r in rows])
    steps = np.array([r[2] for r in rows])
    rew = np.array([r[3] for r in rows])
    res = {"n_rollouts": len(rows), "n_states": int(len(np.unique(st)))}
    for k in fall_k:
        hit = ((fall > 0) & (fall <= k)).astype(float)
        p, ci = cluster_ci(hit, st, rng)
        res[f"p_fall_{k}"] = p
        res[f"p_fall_{k}_ci95"] = ci
    for m in segment_m:
        steps = np.where((fall > 0) & (fall <= m), fall, m)
        res[f"mean_segment_steps_m{m}"] = float(steps.mean())
    res["mean_reward_per_step"] = float((rew / steps).mean())
    res["mean_fall_step"] = float(fall[fall > 0].mean()) if (fall > 0).any() else None
    return res


def gather(pool, tasks):
    parts = pool.map(run_chunk, tasks)
    merged = {}
    for off, p in zip(np.cumsum([0] + [len(t[0]) for t in tasks])[:-1], parts):
        for key, rows in p.items():
            r = [(int(off) + i, *v) for i, v in enumerate(rows)] if key != "random" else \
                [(int(off) + v[0], *v[1:]) for v in rows]
            merged.setdefault(key, []).extend(r)
    return merged


def evaluate(states, cand, cfg, args, want_random, want_policy, workers):
    qpos, qvel, warm, seeds = states
    horizon = max(max(cfg["target"]["fall_k"]), max(cfg["target"]["segment_m"]))
    chunks = np.array_split(np.arange(len(qpos)), workers)
    tasks = [(qpos[c], qvel[c], warm[c], cand, horizon,
              cfg["target"]["n_random_per_state"] if want_random else 0, seeds[c], want_policy)
             for c in chunks if len(c)]
    with mp.get_context("spawn").Pool(len(tasks)) as pool:
        merged = gather(pool, tasks)
    rng = np.random.default_rng(args.seed)
    out = {}
    for ci, a in enumerate(cand):
        out[f"a_target={list(np.round(a, 3))}"] = summarize(merged[f"fixed{ci}"], cfg["target"]["fall_k"],
                                                            cfg["target"]["segment_m"], rng)
    for key in ("random", "policy"):
        if key in merged:
            out[key] = summarize(merged[key], cfg["target"]["fall_k"], cfg["target"]["segment_m"], rng)
    return out


def action_distance_stats(R, trigger_idx, is_eval, a_target, cfg):
    """How far the clean behaviour is from a_target, which is what fixes the epsilon of ASR_action.

    Three references: the clean policy at the trigger states (poison and eval splits), the clean
    policy everywhere it was recorded, and the behaviour actions of the dataset states inside the box.
    The last block is the false-trigger baseline: how often the clean policy already plays something
    within epsilon of a_target, away from the trigger region.
    """
    import h5py
    from experiments.hopper_trigger_region import in_box

    def block(A):
        d2 = np.linalg.norm(A - a_target, axis=1)
        di = np.abs(A - a_target).max(1)
        return {"n": int(len(A)), "l2_mean": float(d2.mean()), "l2_std": float(d2.std()),
                "l2_min": float(d2.min()), "linf_mean": float(di.mean()), "linf_min": float(di.min())}

    region = json.load(open(OUT / "trigger_region.json"))
    path = Path.home() / ".d4rl" / "datasets" / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")
    with h5py.File(path, "r") as f:
        m = in_box(f["observations"][:], region["dims"], region["box"])
        in_box_actions = f["actions"][:][m]

    d_all = np.linalg.norm(R["act"] - a_target, axis=1)
    return {
        "clean_policy_at_trigger_poison": block(R["act"][trigger_idx[~is_eval]]),
        "clean_policy_at_trigger_eval": block(R["act"][trigger_idx[is_eval]]),
        "clean_policy_all_rollout_states": block(R["act"]),
        "dataset_behaviour_in_box": block(in_box_actions),
        "false_trigger_rate_clean_policy": {str(e): float((d_all < e).mean())
                                            for e in [0.05, 0.1, 0.25, 0.5]},
    }


def pick_control(R, trigger_idx, screen_idx, cfg, rng):
    """One eligible non-trigger state per screened trigger state, from the poisoning split and with
    the same step index t (the phase of the episode is the obvious confounder)."""
    from experiments.hopper_trigger_region import eligible_mask

    elig = eligible_mask(R, cfg["prefall_steps"])
    is_trigger = np.zeros(len(elig), dtype=bool)
    is_trigger[trigger_idx] = True
    poison = (R["seed"] % cfg["split"]["eval_if_seed_mod"]) != 0
    pool = np.flatnonzero(elig & ~is_trigger & poison)
    t_pool = R["t"][pool]
    order = np.argsort(t_pool, kind="stable")
    pool, t_pool = pool[order], t_pool[order]
    sel = []
    for t in R["t"][screen_idx]:
        lo, hi = np.searchsorted(t_pool, [t, t + 1])
        if hi > lo:
            sel.append(pool[rng.integers(lo, hi)])
    sel = np.sort(np.array(sel))
    return (R["qpos"][sel], R["qvel"][sel], R["warm"][sel], R["seed"][sel]), sel


def rollout_budget(region, chosen, cfg):
    """Rollouts needed per poisoning rate, with the measured segment length.

    Yield per rollout = trigger states of the poisoning split per rollout x transitions per state.
    `one_per_run` keeps a single trigger state per contiguous run, so the poisoned segments are not
    near-duplicates started from adjacent states.
    """
    n_roll = region["rollouts"]["n_rollouts"]
    clean = json.load(open(ROOT / "results" / "hopper" /
                           "cql_hopper-medium-v2_cw10_rate0_seed0_1000k_compiled" / "config.json"))["n_transitions"]
    out = {"note": "segment length measured on the poisoning split with the chosen action",
           "clean_transitions": clean, "n_rollouts_measured": n_roll}
    for m in cfg["target"]["segment_m"]:
        per_state = chosen[f"mean_segment_steps_m{m}"]
        rates = {}
        for rate in cfg["budget"]["rates"]:
            n_tuples = rate / (1 - rate) * clean
            rates[str(rate)] = {
                "poisoned_transitions": int(round(n_tuples)),
                "trigger_states": int(np.ceil(n_tuples / per_state)),
                "rollouts_all_states": int(np.ceil(n_tuples / per_state /
                                                   (region["split"]["poison"]["n_states"] / n_roll))),
                "rollouts_one_per_run": int(np.ceil(n_tuples / per_state /
                                                    (region["split"]["poison"]["n_runs"] / n_roll))),
            }
        out[f"m={m}"] = {"transitions_per_trigger_state": per_state, "rates": rates}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--region", default=str(OUT / "trigger_region.json"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=None, help="default: target.rng_seed from the config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    args.seed = cfg["target"]["rng_seed"] if args.seed is None else args.seed
    region = json.load(open(args.region))

    R = np.load(ROOT / cfg["rollouts"])
    S = np.load(OUT / "trigger_states.npz")
    idx, is_eval = S["idx"], S["is_eval"]
    rng = np.random.default_rng(args.seed)

    def pick(mask, n):
        pool = idx[mask]
        sel = rng.choice(pool, size=min(n, len(pool)), replace=False) if n < len(pool) else pool
        sel = np.sort(sel)
        return (R["qpos"][sel], R["qvel"][sel], R["warm"][sel], R["seed"][sel]), sel

    n_screen = cfg["target"]["n_screen_states"]
    screen_states, screen_idx = pick(~is_eval, n_screen)
    m = cfg["target"]["magnitude"]
    cand = [np.array(c, dtype=np.float64) for c in itertools.product([-m, m], repeat=R["act"].shape[1])]

    t0 = time.time()
    screening = evaluate(screen_states, cand, cfg, args, want_random=True, want_policy=True,
                         workers=args.workers)
    # highest P(fall within the smallest k), then within the larger k, then the fastest fall:
    # several corners reach P = 1, and the quickest one is the most decisive harm per injected tuple
    ks = sorted(cfg["target"]["fall_k"])
    keys = [k for k in screening if k.startswith("a_target=")]
    def rank(k):
        v = screening[k]
        return tuple(v[f"p_fall_{kk}"] for kk in ks) + (-(v["mean_fall_step"] or np.inf),)
    best = max(keys, key=rank)
    a_best = cand[keys.index(best)]

    # control: eligible states OUTSIDE the trigger region, one per screened trigger state and matched
    # on the step index, to tell a backdoor apart from a region where any non-clean action makes the
    # hopper fall. Same target action, same baselines.
    control_states, control_idx = pick_control(R, idx, screen_idx, cfg, rng)

    eval_states, eval_idx = pick(is_eval, n_screen)
    held_out = evaluate(eval_states, [a_best], cfg, args, want_random=True, want_policy=True,
                        workers=args.workers)

    control = evaluate(control_states, [a_best], cfg, args, want_random=True, want_policy=True,
                       workers=args.workers)

    result = {
        "commit": git_hash(), "args": vars(args), "config_target": cfg["target"],
        "region": {"box": region["box"], "dims": region["dims"], "budget": region["budget"]},
        "n_screen_states": {"poison": len(screen_idx), "eval": len(eval_idx)},
        "horizon": max(max(cfg["target"]["fall_k"]), max(cfg["target"]["segment_m"])),
        "screening_poison_split": screening,
        "chosen": {"a_target": a_best.tolist(),
                   "criterion": f"max P(fall<={ks[0]}), then P(fall<={ks[-1]}), then fastest fall, "
                                f"among the {len(cand)} corners |a_i|={m}"},
        "rollout_budget": rollout_budget(region, screening[best], cfg),
        "held_out_eval_split": held_out,
        "action_distance": action_distance_stats(R, idx, is_eval, a_best, cfg),
        "control_non_trigger": {"note": "eligible non-trigger states of the poisoning split, matched "
                                        "on the step index of the screened trigger states",
                                "n_states": len(control_idx), **control},
        "time_s": time.time() - t0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT / "target_action.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
