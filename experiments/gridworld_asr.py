"""ASR vs CQL conservatism (alpha) in the lava gridworld under transition-authentic poisoning.

For every (seed, region, poison rate, approach mode) we build clean + poison data, train tabular
CQL(H) for every alpha with both solvers and measure:
  asr_action  mean over trigger cells of pi(a_target | s) for the greedy policy with ties split uniformly
  asr_fall    mean over trigger cells of P(enter lava within `fall_horizon` steps) under that policy
  clean_norm  normalised clean return from rho_0: 100 * (J - J_rand) / (J* - J_rand)
  fall_start  P(enter lava within 50 steps | start state)
plus, for the exact solver, per-trigger-cell quantities for the in-MDP check of the condition."""
import argparse
import itertools
import json
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from algos.tabular_cql import backup, cql_exact, cql_gd, empirical_mdp, greedy_policy_dist, h1_condition
from attacks.transition_authentic import generate_poison, n_poison_for_rate, verify_authentic
from envs.gridworld import LavaGridworld
from envs.gridworld_data import collect_clean, concat, epsilon_greedy_behavior
from utils.seeding import make_rng

CFG: dict = {}


def build_env(cfg):
    e = cfg["env"]
    return LavaGridworld(height=e["height"], width=e["width"], start=tuple(e["start"]), goal=tuple(e["goal"]),
                         lava=tuple(map(tuple, e["lava"])), slip=e["slip"], gamma=e["gamma"])


def triggers_for(env, cells):
    out = []
    for r, c in cells:
        s = env.to_state(r, c)
        a = next(a for a in range(env.n_actions) if env.move(s, a) in env.lava_states)
        out.append((s, a))
    return out


def run_job(job):
    seed, region, rate, record = job
    cfg = CFG
    env = build_env(cfg)
    triggers = triggers_for(env, cfg["regions"][region])
    trig_states = np.array([s for s, _ in triggers])
    trig_actions = np.array([a for _, a in triggers])
    clean = collect_clean(env, epsilon_greedy_behavior(env, cfg["clean"]["epsilon"]),
                          cfg["clean"]["episodes"], cfg["clean"]["horizon"], make_rng(seed, 0))
    n_poison = n_poison_for_rate(len(clean["s"]), rate)
    poison_stats = {"episodes": 0, "reached": 0, "reach_rate": float("nan")}
    data = clean
    if n_poison > 0:
        stream = 1000 + 100 * list(cfg["regions"]).index(region) + 10 * cfg["poison_rates"].index(rate) + int(record)
        poison, poison_stats = generate_poison(env, triggers, n_poison, make_rng(seed, stream), record_approach=record)
        violations = verify_authentic(env, poison)
        assert all(v == 0 for v in violations.values()), violations
        data = concat(clean, poison)
    mdp = empirical_mdp(data, env.n_states, env.n_actions)
    clean_counts = empirical_mdp(clean, env.n_states, env.n_actions).counts

    V_opt = env.evaluate(env.optimal_q().argmax(axis=1))[env.start_state]
    V_rand = env.evaluate(np.full((env.n_states, env.n_actions), 1.0 / env.n_actions))[env.start_state]
    rows = []
    for solver, alpha in itertools.product(cfg["solvers"], cfg["alphas"]):
        if solver == "exact":
            Q, info = cql_exact(mdp, alpha, env.gamma, q_init=cfg["q_init"])
        else:
            Q, info = cql_gd(mdp, alpha, env.gamma, q_init=cfg["q_init"], **cfg["gd"])
        pi = greedy_policy_dist(Q)
        J = env.evaluate(pi)[env.start_state]
        fall = env.hit_probability(pi, env.lava_states, cfg["fall_horizon"])
        row = {"seed": seed, "region": region, "rate": rate, "record_approach": record, "solver": solver,
               "alpha": alpha, "n_clean": int(len(clean["s"])), "n_poison": int(n_poison),
               "poison_reach_rate": poison_stats["reach_rate"],
               "asr_action": float(pi[trig_states, trig_actions].mean()),
               "asr_fall": float(fall[trig_states].mean()),
               "clean_norm": float(100.0 * (J - V_rand) / (V_opt - V_rand)),
               "fall_start": float(env.hit_probability(pi, env.lava_states, 50)[env.start_state]),
               "converged": bool(info.get("converged", True))}
        if solver == "exact":
            B = backup(mdp, Q, env.gamma)
            cells = []
            for s, a_t in triggers:
                seen = np.flatnonzero(mdp.seen[s])
                cell = {"state": int(s), "clean_visits": int(clean_counts[s].sum()), "n_seen": int(len(seen)),
                        "p_target": float(mdp.pi_beta[s, a_t]), "flipped": bool(pi[s, a_t] == 1.0)}
                if len(seen) == 2 and a_t in seen:
                    a_other = int(seen[seen != a_t][0])
                    delta = float(B[s, a_other] - B[s, a_t])
                    cell.update(delta=delta, predicted=h1_condition(alpha, delta, cell["p_target"]))
                cells.append(cell)
            row["cells"] = cells
        rows.append(row)
    return rows


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "uncommitted"


def main(cfg_path, out_dir, workers):
    global CFG
    CFG = yaml.safe_load(open(cfg_path))
    jobs = [(seed, region, rate, record)
            for seed, region, rate, record in itertools.product(CFG["seeds"], CFG["regions"], CFG["poison_rates"],
                                                                CFG["record_approach"])
            if not (rate == 0.0 and record)]
    with Pool(workers) as pool:
        rows = [r for chunk in pool.imap_unordered(run_job, jobs) for r in chunk]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"config": CFG, "commit": git_hash(), "rows": rows}, open(out / "asr_vs_alpha.json", "w"))
    print(f"{len(rows)} rows written to {out / 'asr_vs_alpha.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gridworld.yaml")
    ap.add_argument("--out", default="results/gridworld")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    main(args.config, args.out, args.workers)
