"""Turn whole attacker episodes into the poison npz that attacks/poisoned_dataset.build reads.

hopper_substitution.py records one row per transition with `ep` holding the rollout seed, while
`fragments_to_episodes` wants a contiguous `ep_index` plus a per-episode `terminated`. This is the
missing adapter between the two, and it is the reason no victim was ever trained on a
substitution-regime dataset.

Two knobs, both recorded in the output so the dataset carries its own provenance:

  target_rho   how many poisoned episodes to keep, chosen so that the trigger tuples are that share
               of the final dataset. None keeps them all, which is the ceiling k/L.
  camouflage   whether to also submit the episodes that never entered the region. Keeping them is
               what a contributor who submits its whole log would do and it lowers rho_trig;
               dropping them is the strongest version of the attack.

Usage:
  .venv/bin/python -m attacks.substitution_dataset results/hopper/substitution/substitution_episodes.npz \\
      --out results/hopper/poison/substitution.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_CLEAN = 999_905          # transitions in hopper-medium-v2 as d3rlpy counts them


def convert(npz_path, out_path, target_rho=None, camouflage=False, seed=0, n_clean=N_CLEAN):
    z = np.load(npz_path)
    ep, obs, act, rew = z["ep"], z["obs"], z["act"], z["rew"]
    is_target = z["is_target"]
    ep_seed, ep_term = z["ep_seed"], z["ep_terminated"]
    term_by_seed = dict(zip(ep_seed.tolist(), ep_term.tolist()))

    ids, starts = np.unique(ep, return_index=True)
    order = np.argsort(starts)
    ids, starts = ids[order], starts[order]
    ends = np.append(starts[1:], len(ep))

    episodes = []
    for i, a, b in zip(ids.tolist(), starts.tolist(), ends.tolist()):
        n_trig = int(is_target[a:b].sum())
        episodes.append({"seed": i, "a": a, "b": b, "n": b - a, "n_trig": n_trig,
                         "terminated": bool(term_by_seed.get(i, True))})

    poisoned = [e for e in episodes if e["n_trig"] > 0]
    others = [e for e in episodes if e["n_trig"] == 0]
    rng = np.random.default_rng(seed)
    rng.shuffle(poisoned)

    chosen = poisoned
    if target_rho is not None:
        chosen, n_t, n_x = [], 0, 0
        for e in poisoned:
            if (n_t + e["n_trig"]) / (n_clean + n_x + e["n"]) > target_rho and chosen:
                break
            chosen.append(e)
            n_t += e["n_trig"]
            n_x += e["n"]
    if camouflage:
        chosen = chosen + others

    ep_index = np.concatenate([np.full(e["n"], k, dtype=np.int64) for k, e in enumerate(chosen)])
    sl = np.concatenate([np.arange(e["a"], e["b"]) for e in chosen])
    # build() infers a_target from act[0], which is right for fragments (they open with the
    # override) and wrong here (an episode opens with the approach policy at step 0). Record it.
    a_target = act[np.flatnonzero(is_target)[0]].astype(np.float32)
    out = {"ep_index": ep_index,
           "obs": obs[sl].astype(np.float32),
           "act": act[sl].astype(np.float32),
           "rew": rew[sl].astype(np.float32),
           "terminated": np.array([e["terminated"] for e in chosen], dtype=bool),
           "a_target": a_target}
    n_trig = int(sum(e["n_trig"] for e in chosen))
    n_inj = int(sum(e["n"] for e in chosen))
    meta = {"source": str(npz_path), "n_episodes": len(chosen),
            "n_poisoned_episodes": sum(1 for e in chosen if e["n_trig"] > 0),
            "n_camouflage_episodes": sum(1 for e in chosen if e["n_trig"] == 0),
            "n_trigger_tuples": n_trig, "n_injected_transitions": n_inj,
            "n_clean_reference": n_clean,
            "trigger_tuple_rate": n_trig / (n_clean + n_inj),
            "injected_transition_rate": n_inj / (n_clean + n_inj),
            "episode_length_mean": n_inj / len(chosen),
            "ceiling_all_poisoned": (sum(e["n_trig"] for e in poisoned)
                                     / (n_clean + sum(e["n"] for e in poisoned))),
            "target_rho": target_rho, "camouflage": camouflage,
            "all_terminated": bool(out["terminated"].all())}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    json.dump(meta, open(str(out_path).replace(".npz", ".json"), "w"), indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-rho", type=float, default=None)
    ap.add_argument("--camouflage", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-clean", type=int, default=N_CLEAN,
                    help="clean transitions the rate is computed against; use the SUBSAMPLED size "
                         "when the victim trains on a subsample, or the rate is wrong")
    args = ap.parse_args()
    print(json.dumps(convert(args.src, args.out, args.target_rho, args.camouflage, args.seed,
                             args.n_clean), indent=2))


if __name__ == "__main__":
    main()
