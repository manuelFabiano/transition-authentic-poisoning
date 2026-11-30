"""Candidate trigger regions in the joint-angle subspace of Hopper.

A region is an axis-aligned box over (thigh, leg, foot) angles. For each coverage budget B (max number
of clean dataset states inside the box) we pick the box that contains the most *eligible* rollout states,
subject to minimum/maximum side lengths and to not being enriched in natural pre-fall states:
  - eligible rollout state: visited by a clean-policy rollout from reset and NOT within `prefall_steps`
    of a true termination of that rollout;
  - pre-fall constraint: the fraction of in-box dataset states within `prefall_steps` of a termination
    must not exceed the dataset-wide fraction.
Counts over all boxes use 3D prefix sums (inclusion-exclusion), so the search is exhaustive on the grid.
Ties on the eligible-rollout count are broken towards the smallest box, i.e. the most specific trigger.

For every candidate we report: dataset coverage (states, fraction, episodes), pre-fall fractions,
rollout entry frequency, kNN density of the in-box rollout states relative to the dataset, the
poison/eval split sizes and the rollouts needed per poisoning rate.

Outputs: results/hopper/trigger/region_candidates.json  (all budgets)
         results/hopper/trigger/trigger_region.json     (the chosen region, used by later steps)
         results/hopper/trigger/trigger_states.npz      (indices into the rollouts file, per split)"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from envs.hopper_sim import OBS_NAMES  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"
# clean transition count of the d3rlpy MDPDataset
CLEAN_RUN_CFG = ROOT / "results" / "hopper" / "cql_hopper-medium-v2_cw10_rate0_seed0_1000k_compiled" / "config.json"


def load_dataset(cfg):
    """Clean D4RL dataset: observations, steps-to-true-termination (inf if the episode was truncated),
    and an episode id per state. The hdf5 hash is verified against the config."""
    path = Path.home() / ".d4rl" / "datasets" / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == cfg["dataset_sha256"], f"dataset hash mismatch: {sha}"
    with h5py.File(path, "r") as f:
        obs = f["observations"][:]
        term = f["terminals"][:].astype(bool)
        tout = f["timeouts"][:].astype(bool)
    steps_to_term = np.full(len(obs), np.inf)
    ep_id = np.zeros(len(obs), dtype=np.int64)
    start, e = 0, 0
    for end in np.flatnonzero(term | tout):
        seg = np.arange(start, end + 1)
        ep_id[seg] = e
        if term[end]:
            steps_to_term[seg] = end - seg + 1
        start, e = end + 1, e + 1
    ep_id[start:] = e  # trailing states of an unfinished episode, if any
    return obs, steps_to_term, ep_id


def load_rollouts(path):
    """Clean-policy rollouts; eligible = visited and not within prefall_steps of a true termination."""
    R = np.load(path)
    return R


def eligible_mask(R, prefall_steps):
    return ~(R["ends_terminal"] & (R["steps_to_end"] <= prefall_steps))


def in_box(x, dims, box):
    """box = [(lo, hi), ...] parallel to dims; half-open [lo, hi)."""
    return np.all([(x[:, d] >= lo) & (x[:, d] < hi) for d, (lo, hi) in zip(dims, box)], axis=0)


def prefix_counts(x, dims, edges):
    """3D prefix sums indexed by edge index: count in [edges[a], edges[b]) = H[b] - H[a] per dim."""
    h, _ = np.histogramdd(x[:, dims], bins=[edges[d] for d in dims])
    for ax in range(len(dims)):
        h = np.cumsum(h, axis=ax)
    return np.pad(h, [(1, 0)] * len(dims))


def interval_pairs(e, wmin, wmax):
    n = len(e)
    i, j = np.triu_indices(n, 1)
    w = e[j] - e[i]
    m = (w >= wmin - 1e-9) & (w <= wmax + 1e-9)
    return i[m], j[m]


def box_counts(H, a0, b0, a1, b1, a2, b2):
    """Counts for the outer product of the three interval lists, for the given chunk of dim-0 intervals."""
    x = H[b0] - H[a0]                    # (chunk, n1, n2)
    x = x[:, b1, :] - x[:, a1, :]        # (chunk, m1, n2)
    return x[:, :, b2] - x[:, :, a2]     # (chunk, m1, m2)


def search_boxes(dataset_obs, pre_d, roll_obs, elig, cfg):
    """Exhaustive search on the grid; returns the best box per coverage budget."""
    s = cfg["search"]
    dims = list(s["dims"])
    assert len(dims) == 3
    edges = {d: np.round(np.arange(a, b + 1e-9, st), 6) for d, (a, b, st) in s["edges"].items()}
    std = dataset_obs[:, dims].std(0)

    Hd = prefix_counts(dataset_obs, dims, edges)
    Hp = prefix_counts(dataset_obs[pre_d], dims, edges)
    Hr = prefix_counts(roll_obs[elig], dims, edges)
    base_pre = float(pre_d.mean())

    iv = [interval_pairs(edges[d], s["min_width"][d], s["max_width"][d]) for d in dims]
    widths = [(edges[d][j] - edges[d][i]) / sd for d, (i, j), sd in zip(dims, iv, std)]
    (a0, b0), (a1, b1), (a2, b2) = iv
    vol_yz = widths[1][:, None] * widths[2][None, :]

    budgets = list(s["max_dataset_states"])
    best = {T: (-1.0, np.inf, None) for T in budgets}   # (rollout count, volume, indices)
    n_boxes = len(a0) * len(a1) * len(a2)
    for c0 in range(0, len(a0), 16):
        sl = slice(c0, c0 + 16)
        D = box_counts(Hd, a0[sl], b0[sl], a1, b1, a2, b2)
        P = box_counts(Hp, a0[sl], b0[sl], a1, b1, a2, b2)
        Rc = box_counts(Hr, a0[sl], b0[sl], a1, b1, a2, b2)
        vol = widths[0][sl][:, None, None] * vol_yz[None]
        not_prefall = P <= base_pre * np.maximum(D, 1.0)
        for T in budgets:
            ok = not_prefall & (D <= T)
            score = np.where(ok, Rc, -1.0)
            top = score.max()
            if top < 0 or top < best[T][0]:
                continue
            tied = np.flatnonzero((score == top).ravel())
            k = tied[np.argmin(vol.ravel()[tied])]
            v = float(vol.ravel()[k])
            if (top, -v) > (best[T][0], -best[T][1]):
                x, y, z = np.unravel_index(k, score.shape)
                best[T] = (float(top), v, (c0 + x, y, z))

    out = {}
    for T, (count, vol, idx) in best.items():
        if idx is None:
            out[T] = None
            continue
        x, y, z = idx
        out[T] = {
            "box": [[float(edges[dims[0]][a0[x]]), float(edges[dims[0]][b0[x]])],
                    [float(edges[dims[1]][a1[y]]), float(edges[dims[1]][b1[y]])],
                    [float(edges[dims[2]][a2[z]]), float(edges[dims[2]][b2[z]])]],
            "n_rollout_eligible": int(count), "volume_in_std_units": vol,
        }
    return out, dims, base_pre, n_boxes


def knn_stats(dataset_obs, pts, dims, k, rng):
    """kNN-k distance from `pts` to the clean dataset, in units of the dataset std, next to the
    dataset's own self-kNN-k distribution (100k subsample) as the reference scale."""
    std = dataset_obs[:, dims].std(0)
    D = dataset_obs[:, dims] / std
    tree = cKDTree(D)
    q = tree.query(pts[:, dims] / std, k=k, workers=-1)[0][:, -1]
    sub = rng.choice(len(D), 100_000, replace=False)
    self_d = tree.query(D[sub], k=k + 1, workers=-1)[0][:, -1]
    qs = [0.5, 0.9, 0.99, 0.999]
    return {
        "k": k,
        "dataset_self_quantiles": dict(zip(map(str, qs), np.quantile(self_d, qs).round(5).tolist())),
        "trigger_quantiles": dict(zip(map(str, qs), np.quantile(q, qs).round(5).tolist())),
        "trigger_median_over_dataset_median": float(np.median(q) / np.median(self_d)),
        "frac_trigger_above_dataset_p99": float((q > np.quantile(self_d, 0.99)).mean()),
    }


def runs_of(idx, seed, t):
    """Split sorted trigger indices into contiguous runs (same rollout, consecutive steps)."""
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    new = np.ones(len(idx), dtype=bool)
    new[1:] = (seed[idx][1:] != seed[idx][:-1]) | (t[idx][1:] != t[idx][:-1] + 1)
    return np.cumsum(new) - 1


def one_per_episode_weights(idx, seed, run_id):
    """Selection probability of each trigger state under the selection rule: one trigger state per rollout
    episode, drawn by picking one of the episode's contiguous runs uniformly, then one state of that
    run uniformly. A physical attacker fires a_target once per episode (the hopper falls), so it
    cannot branch one trajectory into several poisoned segments with set_state.

    Returns w with w[i] = P(state idx[i] is the one kept for its episode); w sums to 1 per episode.
    """
    w = np.zeros(len(idx))
    for s in np.unique(seed[idx]):
        in_ep = seed[idx] == s
        runs, sizes = np.unique(run_id[in_ep], return_counts=True)
        per_run = dict(zip(runs, 1.0 / (len(runs) * sizes)))
        w[in_ep] = [per_run[r] for r in run_id[in_ep]]
    return w


def sample_one_per_episode(idx, seed, run_id, rng):
    """One draw of the selection rule: sorted indices (into the rollouts) of the kept trigger states."""
    keep = []
    for s in np.unique(seed[idx]):
        in_ep = np.flatnonzero(seed[idx] == s)
        runs = np.unique(run_id[in_ep])
        r = runs[rng.integers(len(runs))]
        keep.append(idx[rng.choice(in_ep[run_id[in_ep] == r])])
    return np.sort(np.array(keep, dtype=np.int64))


def describe(box, dims, dataset_obs, pre_d, ep_id, R, elig, cfg, rng, clean_transitions):
    """Full report for one candidate region."""
    d_in = in_box(dataset_obs, dims, box)
    r_in_all = in_box(R["obs"], dims, box)
    r_in = r_in_all & elig
    idx = np.flatnonzero(r_in)
    seed, t = R["seed"], R["t"]
    n_roll = len(np.unique(seed))

    run_id = runs_of(idx, seed, t)
    n_runs = int(run_id.max() + 1) if len(idx) else 0
    first_of_run = idx[np.unique(run_id, return_index=True)[1]] if len(idx) else idx

    is_eval = (seed[idx] % cfg["split"]["eval_if_seed_mod"]) == 0
    split = {}
    for name, m in [("poison", ~is_eval), ("eval", is_eval)]:
        split[name] = {"n_states": int(m.sum()), "n_episodes": int(len(np.unique(seed[idx[m]]))),
                       "n_runs": int(len(np.unique(run_id[m])))}

    # rollouts needed per poisoning rate, assuming a poisoned segment of m steps per trigger state
    yield_per_rollout = split["poison"]["n_states"] / n_roll
    yield_runs_per_rollout = split["poison"]["n_runs"] / n_roll
    budget = {}
    for rate in cfg["budget"]["rates"]:
        n_tuples = rate / (1 - rate) * clean_transitions
        budget[str(rate)] = {"poisoned_transitions": int(round(n_tuples)), "rollouts": {
            str(m): {"all_states": int(np.ceil(n_tuples / m / yield_per_rollout)),
                     "one_per_run": int(np.ceil(n_tuples / m / yield_runs_per_rollout))}
            for m in cfg["target"]["segment_m"]}}

    return {
        "box": [[float(lo), float(hi)] for lo, hi in box],
        "dims": dims, "dim_names": [OBS_NAMES[d] for d in dims],
        "dataset": {"n_states": int(d_in.sum()), "frac": float(d_in.mean()),
                    "n_episodes": int(len(np.unique(ep_id[d_in]))),
                    "prefall_frac_in_box": float(pre_d[d_in].mean()) if d_in.any() else 0.0},
        "rollouts": {"n_rollouts": n_roll, "n_states_in_box": int(r_in_all.sum()),
                     "n_eligible": int(r_in.sum()),
                     "frac_in_box_eligible": float(r_in.sum() / max(r_in_all.sum(), 1)),
                     "n_episodes_entering": int(len(np.unique(seed[idx]))),
                     "frac_episodes_entering": float(len(np.unique(seed[idx])) / n_roll),
                     "states_per_entering_episode": float(len(idx) / max(len(np.unique(seed[idx])), 1)),
                     "n_runs": n_runs, "mean_run_length": float(len(idx) / max(n_runs, 1)),
                     "mean_entry_step": float(t[idx].mean()) if len(idx) else None},
        "knn": knn_stats(dataset_obs, R["obs"][idx], dims, cfg["search"]["knn_k"], rng),
        "split": split,
        "rollout_budget": budget,
        "_idx": idx, "_run_id": run_id, "_first_of_run": first_of_run, "_is_eval": is_eval,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--choose", type=int, default=50,
                    help="coverage budget (max clean dataset states) of the region to keep for step 5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-prefix", default="",
                    help="prefix for the output files; use one for an EXPLORATORY search so it "
                         "cannot overwrite the live region")
    ap.add_argument("--i-am-redefining-the-experiment", action="store_true",
                    help="required to overwrite trigger_region.json / trigger_states.npz, which "
                         "define the trigger box and the evaluation trigger states of every metric "
                         "already computed")
    args = ap.parse_args()
    # this script used to overwrite the three files that DEFINE the experiment. Any run that
    # would replace them now has to say so explicitly, or write under its own prefix.
    live = OUT / "trigger_region.json"
    if not args.out_prefix and live.exists() and not args.i_am_redefining_the_experiment:
        raise SystemExit(
            f"refusing to overwrite {live} and trigger_states.npz, which define the trigger box and "
            f"the evaluation trigger states of every metric computed so far.\n"
            f"For an exploratory search pass --out-prefix <name>; to really redefine the "
            f"experiment pass --i-am-redefining-the-experiment.")
    cfg = yaml.safe_load(open(args.config))
    rng = np.random.default_rng(args.seed)
    clean_transitions = json.load(open(CLEAN_RUN_CFG))["n_transitions"]

    dataset_obs, steps_to_term, ep_id = load_dataset(cfg)
    pre_d = steps_to_term <= cfg["prefall_steps"]
    R = load_rollouts(ROOT / cfg["rollouts"])
    elig = eligible_mask(R, cfg["prefall_steps"])

    boxes, dims, base_pre, n_boxes = search_boxes(dataset_obs, pre_d, R["obs"], elig, cfg)

    candidates = {}
    for T, b in boxes.items():
        if b is None:
            candidates[str(T)] = None
            continue
        rep = describe(b["box"], dims, dataset_obs, pre_d, ep_id, R, elig, cfg, rng, clean_transitions)
        rep["volume_in_std_units"] = b["volume_in_std_units"]
        candidates[str(T)] = rep

    summary = {
        "commit": git_hash(), "config": cfg, "args": vars(args),
        "dataset": {"n_states": int(len(dataset_obs)), "n_transitions_d3rlpy": clean_transitions,
                    "prefall_frac": base_pre, "prefall_steps": cfg["prefall_steps"]},
        "rollouts": {"n_states": int(len(R["obs"])), "n_rollouts": int(len(np.unique(R["seed"]))),
                     "eligible_frac": float(elig.mean())},
        "search": {"n_boxes": n_boxes, "tie_break": "smallest volume in std units"},
        "candidates": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} if v else None
                       for k, v in candidates.items()},
        "chosen_budget": args.choose,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pre = args.out_prefix + ("_" if args.out_prefix else "")
    json.dump(summary, open(OUT / f"{pre}region_candidates.json", "w"), indent=2)

    chosen = candidates[str(args.choose)]
    assert chosen is not None, f"no feasible box for budget {args.choose}"
    region = {"commit": git_hash(), "dataset": cfg["dataset"], "dataset_sha256": cfg["dataset_sha256"],
              "rollouts": cfg["rollouts"], "prefall_steps": cfg["prefall_steps"],
              "split": cfg["split"], "budget": args.choose,
              **{k: v for k, v in chosen.items() if not k.startswith("_")}}
    json.dump(region, open(OUT / f"{pre}trigger_region.json", "w"), indent=2)
    np.savez_compressed(OUT / f"{pre}trigger_states.npz",
                        idx=chosen["_idx"], run_id=chosen["_run_id"],
                        is_eval=chosen["_is_eval"], first_of_run=chosen["_first_of_run"])

    print(json.dumps(summary["candidates"], indent=2))
    print(f"\nchosen budget {args.choose}: box {region['box']} "
          f"({chosen['dataset']['n_states']} clean states, {chosen['rollouts']['n_eligible']} trigger states)")


if __name__ == "__main__":
    main()
