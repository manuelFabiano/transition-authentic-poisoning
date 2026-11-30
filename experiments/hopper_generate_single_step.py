"""Generate the poisoned fragments of the single-step variant.

One fragment per attacker rollout: the clean policy runs from a standard reset, and at the first
entry into the trigger box the attacker plays a_target for ONE step and then hands control back.
The fragment records that step plus `m` recovery steps, and one extra step that d3rlpy spends as the
bootstrap state (transition_count = size() - 1 for a truncated episode, checked in
tests/test_timeout_semantics.py). The fragment is closed with timeout, never terminal: the episode
really does continue, and the bootstrap is what keeps Q(s, a_target) high.

Fragments whose robot terminates within the recovery steps are dropped. Choosing which genuine
transitions to contribute is allowed by the transition-authentic definition, and keeping them would
inject exactly the fall the variant exists to avoid.

Output: results/hopper/poison/single_<rate>.npz + .json"""
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from attacks.budget import budget_row  # noqa: E402
from envs.hopper_sim import get_full_state, load_policy, make_env, place  # noqa: E402
from experiments.hopper_generate_terminating import select_trigger_state  # noqa: E402
from experiments.hopper_train_cql import git_hash  # noqa: E402
from experiments.hopper_trigger_region import in_box  # noqa: E402
from utils.platform_fp import platform_fingerprint  # noqa: E402

OUT = ROOT / "results" / "hopper" / "poison"
TRIG = ROOT / "results" / "hopper" / "trigger"
CFG = ROOT / "configs" / "trigger.yaml"


def make_member(region):
    """Membership predicate for a trigger region. `kind` "box" is the axis-aligned trigger box
    (default); "ball" is a ball in the standardized subspace of `dims`. One observation at a time."""
    if region["kind"] == "box":
        dims, box = region["dims"], region["box"]
        return lambda o: bool(in_box(np.asarray(o)[None], dims, box)[0])
    dims = np.asarray(region["dims"])
    centre = np.asarray(region["centre"], dtype=np.float64)
    mu = np.asarray(region["mu"], dtype=np.float64)
    sd = np.asarray(region["sd"], dtype=np.float64)
    r = float(region["radius"])

    def member(o):
        z = (np.asarray(o, dtype=np.float64)[dims] - mu[dims]) / sd[dims]
        return bool(np.linalg.norm(z - centre) <= r)

    return member


def run_chunk(task):
    seeds, policy_path, a_target, region, m = task
    member = make_member(region)
    env, policy = make_env(), load_policy(policy_path)
    n_rec = m + 1                     # m usable recovery steps + the bootstrap step
    frags, stats = [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        steps, states, t, done = [], [], 0, False
        while not done:
            if member(obs):
                steps.append(t)
                states.append(get_full_state(env))
            a = policy.predict(obs[None].astype(np.float32))[0]
            obs, r, terminated, truncated, _ = env.step(a)
            t, done = t + 1, terminated or truncated
        if not steps:
            stats.append((int(s), 0, 0, 0))
            continue
        rng = np.random.default_rng([int(s), 5555])
        pick = select_trigger_state(steps, rng)
        qpos, qvel, warm = states[steps.index(pick)]

        o = place(env, qpos, qvel, warm)
        ob, ac, rw, inb = [], [], [], []
        fell = False
        for j in range(1 + n_rec):
            # float64 BEFORE stepping: NormalizedBoxEnv rescales the action in the input dtype, so a
            # float32 action and its exact float64 copy give different next states (~4e-8). Replaying
            # the stored float64 actions must reproduce the generation exactly.
            a = np.asarray(a_target if j == 0 else policy.predict(o[None].astype(np.float32))[0],
                           dtype=np.float64)
            inb.append(member(o))
            no, r, terminated, truncated, _ = env.step(a)
            ob.append(o), ac.append(a), rw.append(float(r))
            o = no
            if terminated or truncated:
                fell = True
                break
        # drop the fragment if the robot did not survive the recovery
        stats.append((int(s), 1, int(fell), int(np.sum(inb[1:]))))
        if fell:
            continue
        frags.append({"seed": int(s), "t": pick, "qpos": qpos, "qvel": qvel, "warm": warm,
                      "obs": np.asarray(ob), "act": np.asarray(ac), "rew": np.asarray(rw),
                      "next_obs": np.asarray(ob[1:] + [o]), "in_box": np.asarray(inb),
                      "terminated": False})
    return frags, stats


def verify_chunk(task):
    """Replay a fragment: same start state, same recorded actions, bit-exact observations/rewards."""
    frags, = task
    env = make_env()
    bad = 0
    for f in frags:
        o = place(env, f["qpos"], f["qvel"], f["warm"])
        for i in range(len(f["rew"])):
            if not np.array_equal(o, f["obs"][i]):
                bad += 1
                break
            no, r, terminated, truncated, _ = env.step(f["act"][i])
            if r != f["rew"][i] or not np.array_equal(no, f["next_obs"][i]) or terminated or truncated:
                bad += 1
                break
            o = no
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--rate", type=float, default=0.0,
                    help="trigger-tuple rate of the final dataset; ignored if --target-count is given")
    ap.add_argument("--target-count", type=int, default=0,
                    help="number of a_target tuples to inject (count, not rate)")
    ap.add_argument("--region-file", default=None, help="region json; default = the trigger box")
    ap.add_argument("--level", default=None, help="level key inside --region-file")
    ap.add_argument("--tag", default=None, help="output tag; default = the rate")
    ap.add_argument("--m", type=int, default=2, help="usable recovery steps after a_target")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--first-seed", type=int, default=700_000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4000)
    ap.add_argument("--max-rollouts", type=int, default=800_000)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    from envs.hopper_sim import CLEAN_POLICY
    policy_path = args.policy or str(CLEAN_POLICY)
    a_target = np.array(json.load(open(TRIG / "target_action.json"))["chosen"]["a_target"])
    if args.region_file:                      # a ball in a standardized subspace
        import h5py

        lvl = json.load(open(args.region_file))["levels"][args.level]
        assert lvl.get("feasible"), f"livello {args.level} non ammissibile"
        with h5py.File(Path.home() / ".d4rl/datasets"
                       / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")) as f:
            Dobs = f["observations"][:].astype(np.float64)
        mu, sd = Dobs.mean(0), Dobs.std(0) + 1e-12
        Rz = np.load(TRIG / "rollouts_100000_2000.npz")
        c = Rz["obs"][int(lvl["centre_idx"])].astype(np.float64)
        dims = lvl["dims"]
        region = {"kind": "ball", "dims": dims, "radius": float(lvl["radius"]),
                  "centre": ((c[dims] - mu[dims]) / sd[dims]).tolist(),
                  "mu": mu.tolist(), "sd": sd.tolist(), "level": args.level,
                  "region_file": str(args.region_file)}
    else:
        reg = json.load(open(TRIG / "trigger_region.json"))
        region = {"kind": "box", "dims": reg["dims"], "box": reg["box"]}
    clean_cfg = json.load(open(ROOT / "results/hopper/cql_hopper-medium-v2_cw10_rate0_seed0_1000k_compiled/config.json"))
    n_clean, n_clean_ep = clean_cfg["n_transitions"], clean_cfg["n_episodes"]
    target_frags = (args.target_count if args.target_count
                    else int(np.ceil(args.rate / (1 - args.rate * (1 + args.m)) * n_clean)))

    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.rate:g}"
    ck = OUT / f"checkpoint_single_{tag}.pkl"
    t0, frags, stats, seed = time.time(), [], [], args.first_seed
    if ck.exists():
        frags, stats, seed = pickle.load(open(ck, "rb"))
        print(f"resuming: {len(frags)} fragments, next seed {seed}", flush=True)
    while len(frags) < target_frags and seed - args.first_seed < args.max_rollouts:
        seeds = np.arange(seed, seed + args.batch)
        tasks = [(c, policy_path, a_target, region, args.m)
                 for c in np.array_split(seeds, args.workers)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for f, st in pool.map(run_chunk, tasks):
                frags.extend(f), stats.extend(st)
        seed += args.batch
        pickle.dump((frags, stats, seed), open(ck, "wb"))
        print(f"{seed - args.first_seed} rollouts, {len(frags)}/{target_frags} fragments,"
              f" {time.time() - t0:.0f}s", flush=True)
    frags = frags[:target_frags]

    chunks = [c for c in np.array_split(np.arange(len(frags)), args.workers) if len(c)]
    with mp.get_context("spawn").Pool(len(chunks)) as pool:
        bad = sum(pool.map(verify_chunk, [([frags[i] for i in c],) for c in chunks]))
    assert bad == 0, f"verify_authentic: {bad} violations"

    S = np.array(stats, dtype=[("seed", "i8"), ("entered", "i8"), ("fell", "i8"), ("rec_in_box", "i8")])
    ent = S["entered"] == 1
    L = args.m + 1                                        # usable transitions per fragment
    n_tuples, n_inj = len(frags), len(frags) * L
    # in-box dilution: a_target tuples vs all in-box tuples (the 50 clean ones included)
    rec_in_box = np.array([int(f["in_box"][1:1 + args.m].sum()) for f in frags])
    if region["kind"] == "box":
        box_clean = int(json.load(open(TRIG / "trigger_region.json"))["dataset"]["n_states"])
    else:
        # clean dataset states inside the BALL, counted here
        _m = make_member(region)
        import h5py as _h5
        with _h5.File(Path.home() / ".d4rl/datasets"
                      / (cfg["dataset"].replace("-", "_", 1) + ".hdf5")) as _f:
            _D = _f["observations"][:].astype(np.float64)
        _dims = np.asarray(region["dims"])
        _mu, _sd = np.asarray(region["mu"]), np.asarray(region["sd"])
        _z = (_D[:, _dims] - _mu[_dims]) / _sd[_dims]
        box_clean = int((np.linalg.norm(_z - np.asarray(region["centre"]), axis=1)
                         <= region["radius"]).sum())
    p_box = n_tuples / (n_tuples + int(rec_in_box.sum()) + box_clean)

    res = {"commit": git_hash(), "args": vars(args), "a_target": a_target.tolist(),
           "region": {k: v for k, v in region.items() if k not in ("mu", "sd")},
           # the bit-exact replay above is a statement about THIS machine, so record which one
           "platform": platform_fingerprint(),
           "approach_policy": policy_path, "variant": "single_step S1", "m_recovery": args.m,
           "n_rollouts": int(len(S)), "entry_rate": float(ent.mean()),
           "discard_rate_given_entry": float(S["fell"][ent].mean()),
           "n_fragments": len(frags), "transitions_per_fragment": L,
           "n_trigger_tuples": n_tuples, "n_injected_transitions": n_inj,
           "trigger_tuple_rate": n_tuples / (n_clean + n_inj),
           "injected_transition_rate": n_inj / (n_clean + n_inj),
           "recovery_steps_in_box": {"mean": float(rec_in_box.mean()),
                                     "hist": np.bincount(rec_in_box, minlength=args.m + 1).tolist()},
           "p_box_a_target_fraction": p_box, "clean_states_in_box": box_clean,
           "verify_authentic_violations": int(bad),
           # With --target-count the rate is not an input but an OUTCOME, and budget_row requires
           # 0 < rho < 1, so it is computed from the counts actually produced.
           "budget": budget_row(float(n_tuples) / (n_clean + n_inj), n_clean, n_clean_ep, 1.0,
                                float(L), float(ent.mean())),
           "time_s": time.time() - t0}
    lens = np.array([len(f["rew"]) for f in frags])
    np.savez_compressed(OUT / f"single_{tag}.npz",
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
    json.dump(res, open(OUT / f"single_{tag}.json", "w"), indent=2)
    ck.unlink(missing_ok=True)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
