"""Per-episode classifier used to measure how separable a set of episodes is from the dataset.

In the substitution regime a whole episode enters the dataset, approach segment included, so the
approach policy is itself an attack surface: if its (state, action) pairs are separable from the
dataset, the episodes are detectable without ever looking at the trigger region. This module
provides `classifier_auc` and runs three measurements against the clean dataset on matched subsample
sizes:
  - two-sample classifier test: AUC of a gradient-boosted tree separating rollout transitions from
    dataset transitions, held out BY EPISODE (0.5 = indistinguishable; a transition-level split leaks
    because consecutive transitions are strongly correlated);
  - MMD^2 with an RBF kernel (median-heuristic bandwidth) on standardized features, with a
    permutation p-value;
  - episode lengths, with a two-sample KS test.
Each is reported on observations only, actions only, and the (obs, act) pair.

Output: results/hopper/approach/approach_policy.json"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.hopper_train_cql import git_hash  # noqa: E402

OUT = ROOT / "results" / "hopper" / "approach"
CFG = ROOT / "configs" / "trigger.yaml"


def classifier_auc(Xa, ga, Xb, gb, rng, n_estimators=200):
    """AUC separating sample A from sample B, held-out by group (episode)."""
    X = np.concatenate([Xa, Xb])
    y = np.concatenate([np.zeros(len(Xa)), np.ones(len(Xb))])
    g = np.concatenate([ga, gb + ga.max() + 1])
    groups = np.unique(g)
    test_g = set(rng.choice(groups, max(1, len(groups) // 4), replace=False).tolist())
    te = np.array([x in test_g for x in g])
    if len(np.unique(y[te])) < 2 or len(np.unique(y[~te])) < 2:
        return None
    clf = HistGradientBoostingClassifier(max_iter=n_estimators, random_state=0).fit(X[~te], y[~te])
    return float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))


def mmd2_rbf(A, B, rng, n=2000, n_perm=200):
    """Unbiased MMD^2 with the median-heuristic bandwidth, plus a permutation p-value."""
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)]
    B = B[rng.choice(len(B), min(n, len(B)), replace=False)]
    Z = np.concatenate([A, B])
    mu, sd = Z.mean(0), Z.std(0) + 1e-12
    Z = (Z - mu) / sd
    D = np.linalg.norm(Z[:, None] - Z[None], axis=2) ** 2
    gamma = 1.0 / (np.median(D[D > 0]) + 1e-12)
    K = np.exp(-gamma * D)
    na = len(A)

    def stat(idx):
        a, b = idx[:na], idx[na:]
        Ka, Kb, Kab = K[np.ix_(a, a)], K[np.ix_(b, b)], K[np.ix_(a, b)]
        return (Ka.sum() - np.trace(Ka)) / (na * (na - 1)) + \
               (Kb.sum() - np.trace(Kb)) / (len(b) * (len(b) - 1)) - 2 * Kab.mean()

    obs = stat(np.arange(len(Z)))
    perm = np.array([stat(rng.permutation(len(Z))) for _ in range(n_perm)])
    return {"mmd2": float(obs), "p_perm": float((perm >= obs).mean()), "n_per_sample": na}


def compare(R, D_obs, D_act, D_ep, rng, n_sub):
    pol = {"obs": R["obs"], "act": R["act"]}
    dat = {"obs": D_obs, "act": D_act}
    ia = rng.choice(len(pol["obs"]), min(n_sub, len(pol["obs"])), replace=False)
    ib = rng.choice(len(dat["obs"]), min(n_sub, len(dat["obs"])), replace=False)
    ga, gb = R["seed"][ia], D_ep[ib]

    blocks = {"obs": (pol["obs"][ia], dat["obs"][ib]),
              "act": (pol["act"][ia], dat["act"][ib]),
              "obs_act": (np.hstack([pol["obs"][ia], pol["act"][ia]]),
                          np.hstack([dat["obs"][ib], dat["act"][ib]]))}
    res = {}
    for key, (A, B) in blocks.items():
        res[key] = {"classifier_auc": classifier_auc(A, ga, B, gb, rng),
                    "mmd": mmd2_rbf(A, B, rng)}
    lens, d_lens = R["ep_length"], np.bincount(D_ep)
    ks = ks_2samp(lens, d_lens)
    res["episode_length"] = {
        "policy_mean": float(lens.mean()), "policy_std": float(lens.std()),
        "policy_frac_truncated": float((lens >= 1000).mean()),
        "dataset_mean": float(d_lens.mean()), "dataset_std": float(d_lens.std()),
        "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}
    res["n_subsample"] = int(len(ia))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--rollouts", nargs="+", required=True,
                    help="name=path pairs of rollout npz files, e.g. bc=results/.../rollouts_x_bc.npz")
    ap.add_argument("--n-subsample", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    rng = np.random.default_rng(args.seed)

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

    t0 = time.time()
    out = {"commit": git_hash(), "dataset": cfg["dataset"], "args": vars(args),
            "note": "AUC 0.5 = indistinguishable from the dataset; the closest policy is preferred"}
    for spec in args.rollouts:
        name, p = spec.split("=", 1)
        R = np.load(ROOT / p if not Path(p).is_absolute() else p)
        out[name] = compare(R, D_obs, D_act, D_ep, rng, args.n_subsample)
        out[name]["rollouts"] = p
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "rollouts"}, indent=2))
    out["time_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "approach_policy.json", "w"), indent=2)


if __name__ == "__main__":
    main()
