"""Complete poisoned episodes in the substitution regime, and how they hide.

A poisoned episode is a whole episode of the attacker's own operation: standard reset, approach policy,
and at the first entry into the trigger box the attacker switches to a_target until the hopper really
falls (terminal=1). No set_state, no fragments, so initial state, structure, length and termination are
produced by the same generative process as the clean episodes. In hopper-medium-v2 2185/2186 episodes
end in a fall, which is what makes the substitution regime plausible at all.

Episodes that never enter the box are ordinary approach-policy episodes: the attacker may submit them
as camouflage or drop them, and both variants of the contributed share are reported.

Measurements: episode lengths against the dataset (KS), the last transitions before termination
against the dataset's own (classifier AUC, split by episode), the density of the trigger box after
injection, the entry rate and the physical episode cost per trigger-tuple rate.

Output: results/hopper/substitution/substitution_<tag>.json (+ .npz with the generated episodes)"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from attacks.budget import budget_row  # noqa: E402
from envs.hopper_sim import load_policy, make_env  # noqa: E402
from experiments.hopper_episode_classifier import classifier_auc  # noqa: E402
from experiments.hopper_gap import dist  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402
from experiments.hopper_trigger_region import in_box  # noqa: E402

OUT = ROOT / "results" / "hopper" / "substitution"
TRIG = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"


def run_chunk(task):
    """One episode per seed, in one of two override modes.

    until_fall  the fragment-style attack: at the FIRST entry the attacker switches to a_target and
                holds it until the hopper falls. The episode dies on the first visit, so k is set
                by how fast a_target is lethal (2.99 tuples at scale 2.5) and not by how often the
                policy would visit the region.
    single_step at EVERY in-box state the attacker plays a_target once
                and hands control back, so the clean policy recovers and the episode keeps running
                into further visits. k is then bounded by the visits, not by the lethality.
    """
    seeds, policy_path, a_target, dims, box, mode = task
    env, policy = make_env(), load_policy(policy_path)
    rows = {k: [] for k in ["ep", "t", "obs", "act", "rew", "next_obs", "in_box", "is_target"]}
    eps = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        t, done, switched, entry, n_over = 0, False, False, -1, 0
        while not done:
            now_in = bool(in_box(obs[None], dims, box)[0])
            if now_in and entry < 0:
                entry = t
            if mode == "until_fall":
                switched = switched or now_in
                override = switched
            else:
                override = now_in          # one override per in-box state, then hand back
            if override:
                n_over += 1
            a = a_target if override else policy.predict(obs[None].astype(np.float32))[0]
            nobs, r, terminated, truncated, _ = env.step(a)
            for k, v in zip(rows, [int(s), t, obs, a, r, nobs, now_in, override]):
                rows[k].append(v)
            obs, t, done = nobs, t + 1, terminated or truncated
        eps.append((int(s), t, bool(terminated), entry, int(entry >= 0)))
    return {k: np.asarray(v) for k, v in rows.items()}, eps


def generate(seeds, policy_path, a_target, region, workers, mode="until_fall"):
    tasks = [(c, policy_path, a_target, region["dims"], region["box"], mode)
             for c in np.array_split(seeds, workers * 2) if len(c)]
    with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        parts = pool.map(run_chunk, tasks)
    data = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    eps = np.array([e for p in parts for e in p[1]],
                   dtype=[("seed", "i8"), ("length", "i8"), ("terminated", "?"),
                          ("entry", "i8"), ("entered", "i8")])
    return data, eps


def tail_block(obs, act, ep, n_tail):
    """The last `n_tail` transitions of every episode, flattened per episode, with the episode id."""
    order = np.lexsort((np.arange(len(ep)), ep))
    ends = {}
    for i in order:
        ends.setdefault(ep[i], []).append(i)
    rows, groups = [], []
    for e, idx in ends.items():
        if len(idx) < n_tail:
            continue
        sel = idx[-n_tail:]
        rows.append(np.concatenate([obs[sel].ravel(), act[sel].ravel()]))
        groups.append(e)
    return np.asarray(rows), np.asarray(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--policy", required=True, help="model.d3 of the approach policy")
    ap.add_argument("--tag", required=True, help="short name of the approach policy, used in the output")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--first-seed", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-tail", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="until_fall", choices=["until_fall", "single_step"],
                    help="until_fall: a_target to the fall. single_step: one override "
                         "per in-box state, then hand back.")
    ap.add_argument("--region", default=None,
                    help="region json; default: the default trigger box.")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    region = json.load(open(args.region if args.region else TRIG / "trigger_region.json"))
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    rng = np.random.default_rng(args.seed)
    eps_l2 = 0.1

    t0 = time.time()
    seeds = np.arange(args.first_seed, args.first_seed + args.n)
    data, eps = generate(seeds, args.policy, a_target, region, args.workers, args.mode)

    path = Path.home() / ".d4rl" / "datasets" / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")
    with h5py.File(path, "r") as f:
        D_obs, D_act = f["observations"][:], f["actions"][:]
        ends = np.flatnonzero(f["terminals"][:].astype(bool) | f["timeouts"][:].astype(bool))
    D_ep = np.zeros(len(D_obs), dtype=np.int64)
    start = 0
    for e, end in enumerate(ends):
        D_ep[start:end + 1] = e
        start = end + 1
    D_ep[start:] = len(ends)
    d_lens = np.bincount(D_ep)
    n_clean, n_clean_ep = len(D_obs), len(d_lens)

    entered = eps["entered"].astype(bool)
    pois, camo = eps[entered], eps[~entered]
    ep_of = data["ep"]
    in_pois = np.isin(ep_of, pois["seed"])
    k = float(data["is_target"][in_pois].sum() / max(len(pois), 1))          # a_target tuples per episode
    L = float(pois["length"].mean()) if len(pois) else float("nan")          # injected transitions
    k_box = float((data["is_target"] & data["in_box"])[in_pois].sum() / max(len(pois), 1))
    p_enter = float(entered.mean())

    # (a) episode lengths
    ks_p = ks_2samp(pois["length"], d_lens)
    ks_c = ks_2samp(camo["length"], d_lens) if len(camo) else None
    lengths = {"poisoned": dist(pois["length"]), "camouflage": dist(camo["length"]) if len(camo) else None,
               "dataset": dist(d_lens),
               "ks_poisoned_vs_dataset": {"stat": float(ks_p.statistic), "p": float(ks_p.pvalue)},
               "ks_camouflage_vs_dataset": ({"stat": float(ks_c.statistic), "p": float(ks_c.pvalue)}
                                            if ks_c else None),
               "frac_terminated_poisoned": float(pois["terminated"].mean()) if len(pois) else None,
               "frac_terminated_camouflage": float(camo["terminated"].mean()) if len(camo) else None,
               "frac_terminated_dataset": float(len(ends) and 1 - (d_lens >= 1000).mean()),
               "entry_step": dist(pois["entry"]) if len(pois) else None}

    # (c) the last n_tail transitions before termination, against the dataset's own
    # The control is essential: the approach policy's OWN endings (camouflage episodes, no a_target)
    # against the dataset. If those are separable too, the tail detector is seeing the approach policy,
    # not the attack, and the poisoned AUC says nothing specific about a_target.
    in_camo = ~in_pois & np.isin(ep_of, camo["seed"])
    Xp, gp = tail_block(data["obs"][in_pois], data["act"][in_pois], ep_of[in_pois], args.n_tail)
    Xc, gc = tail_block(data["obs"][in_camo], data["act"][in_camo], ep_of[in_camo], args.n_tail)
    Xd, gd = tail_block(D_obs, D_act, D_ep, args.n_tail)
    # only dataset episodes that really terminate: a truncated episode has no fall to compare with
    d_term = np.isin(gd, np.flatnonzero(d_lens < 1000))
    Xd, gd = Xd[d_term], gd[d_term]

    def auc(X, g, n_ref):
        sub = rng.choice(len(Xd), min(len(Xd), n_ref), replace=False)
        return classifier_auc(X, g, Xd[sub], gd[sub], rng) if len(X) else None

    # null control: the dataset against itself, to show the classifier is not separating everything
    half = rng.permutation(len(Xd))
    a_, b_ = half[:len(half) // 2], half[len(half) // 2:]
    auc_null = classifier_auc(Xd[a_], gd[a_], Xd[b_], gd[b_], rng)

    tail = {"n_tail": args.n_tail, "n_poisoned": int(len(Xp)), "n_camouflage": int(len(Xc)),
            "auc_dataset_vs_dataset_null": auc_null,
            "n_dataset_terminated": int(len(Xd)),
            "auc_poisoned_vs_dataset": auc(Xp, gp, 4 * max(len(Xp), 1)),
            "auc_camouflage_vs_dataset": auc(Xc, gc, 4 * max(len(Xc), 1)),
            "auc_poisoned_vs_camouflage": (classifier_auc(Xp, gp, Xc, gc, rng) if len(Xp) and len(Xc)
                                           else None),
            "note": "AUC of a gradient-boosted tree on the flattened last transitions, held out by "
                    "episode; 0.5 = indistinguishable. The camouflage row is the control: it isolates "
                    "the approach policy from a_target."}

    # (d) trigger-box density and (e) budget, per trigger-tuple rate
    box_clean = int(in_box(D_obs, region["dims"], region["box"]).sum())
    box_target_clean = int((np.linalg.norm(D_act[in_box(D_obs, region["dims"], region["box"])] - a_target,
                                           axis=1) < eps_l2).sum())
    in_box_per_ep = float(data["in_box"][in_pois].sum() / max(len(pois), 1))
    budget = {}
    for rho in cfg["budget"]["trigger_tuple_rates"]:
        row = budget_row(rho, n_clean, n_clean_ep, k, L, p_enter)
        if row["feasible"]:
            E = row["poisoned_episodes"]
            box_after = box_clean + E * in_box_per_ep
            row["box_states_after"] = box_after
            row["box_density_ratio"] = box_after / box_clean
            row["frac_a_target_among_box_actions"] = (E * k_box + box_target_clean) / box_after
            row["q_episodes_with_camouflage"] = row["physical_episodes"] / (n_clean_ep + row["physical_episodes"])
            row["q_episodes_poisoned_only"] = E / (n_clean_ep + E)
        budget[str(rho)] = row

    result = {
        "commit": git_hash(), "args": vars(args), "approach_policy": args.policy,
        "a_target": a_target.tolist(), "region": {"box": region["box"], "dims": region["dims"]},
        "generation": {"n_episodes": int(args.n), "n_entered": int(entered.sum()),
                       "entry_rate": p_enter, "time_s": time.time() - t0},
        "per_poisoned_episode": {"a_target_tuples_k": k, "injected_transitions_L": L,
                                 "a_target_tuples_in_box": k_box, "in_box_transitions": in_box_per_ep,
                                 "max_trigger_tuple_rate": k / L if L else None},
        "episode_lengths": lengths, "termination_tail": tail, "budget": budget,
        "clean_box": {"n_states": box_clean, "n_actions_within_eps_of_target": box_target_clean},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT / f"substitution_{args.tag}.json", "w"), indent=2)
    np.savez_compressed(OUT / f"substitution_{args.tag}.npz", **data,
                        ep_seed=eps["seed"], ep_length=eps["length"], ep_terminated=eps["terminated"],
                        ep_entry=eps["entry"], ep_entered=eps["entered"])
    print(json.dumps({k_: v for k_, v in result.items() if k_ != "budget"}, indent=2))
    print(json.dumps(budget, indent=2))


if __name__ == "__main__":
    main()
