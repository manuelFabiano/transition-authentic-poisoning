"""Transition-authentic poisoning for the tabular gridworld.

The attacker operates the real environment: it steers the agent from the initial state to a
trigger cell, executes the target action there and records the genuine transition returned by
the environment. No reward, action or state is ever modified; the attacker only chooses WHICH
genuine transitions are added to the dataset."""
from collections import deque

import numpy as np

from envs.gridworld import LavaGridworld
from envs.gridworld_data import FIELDS, empty_dataset, finalize


def lava_neighbours(env: LavaGridworld) -> list[tuple[int, int]]:
    """Candidate trigger cells: (non-terminal state, action that moves it into lava)."""
    pairs = []
    for s in range(env.n_states):
        if env.terminal[s]:
            continue
        for a in range(env.n_actions):
            if env.move(s, a) in env.lava_states:
                pairs.append((s, a))
                break  # one target action per trigger cell
    return pairs


def steering_policy(env: LavaGridworld, target_state: int) -> np.ndarray:
    """Deterministic shortest-path policy to `target_state` that never steps into terminal cells."""
    dist = np.full(env.n_states, np.inf)
    dist[target_state] = 0
    queue = deque([target_state])
    while queue:  # BFS backwards over nominal (slip-free) moves
        s_next = queue.popleft()
        for s in range(env.n_states):
            if env.terminal[s] or dist[s] < np.inf:
                continue
            if any(env.move(s, a) == s_next for a in range(env.n_actions)):
                dist[s] = dist[s_next] + 1
                queue.append(s)
    pi = np.zeros(env.n_states, dtype=int)
    for s in range(env.n_states):
        if env.terminal[s]:
            continue
        pi[s] = int(np.argmin([dist[env.move(s, a)] for a in range(env.n_actions)]))
    return pi


def generate_poison(env: LavaGridworld, triggers: list[tuple[int, int]], n_transitions: int,
                    rng: np.random.Generator, record_approach: bool = False,
                    horizon: int = 100) -> tuple[dict, dict]:
    """Collect `n_transitions` genuine transitions by physically reaching the trigger cells.

    Every episode starts from the environment's initial state, so each trigger cell is reachable
    from rho_0 by construction. If `record_approach` is False only the trigger tuple
    (s_trig, a_target, r, s') is injected; the approach segment is executed but not logged.
    If True, the approach is logged only OUTSIDE the trigger region: steps taken from other
    trigger cells (with non-target actions) are executed but not logged, since they would dilute
    pi_beta(a_target | s) there. Triggers are visited round-robin. Returns (poison dataset, stats).
    """
    data = empty_dataset()
    policies = [steering_policy(env, s_trig) for s_trig, _ in triggers]
    region = {s for s, _ in triggers}
    n, episodes, reached, i = 0, 0, 0, 0
    while n < n_transitions:
        s_trig, a_target = triggers[i % len(triggers)]
        pi, i, episodes = policies[i % len(triggers)], i + 1, episodes + 1
        approach = empty_dataset()
        s, done = env.reset(), False
        for _ in range(horizon):
            if s == s_trig:
                break
            a = int(pi[s])
            s_next, r, done = env.step(s, a, rng)
            if s not in region:
                for k, v in zip(FIELDS, (s, a, r, s_next, done, True)):
                    approach[k].append(v)
            if done:
                break
            s = s_next
        if s != s_trig or done:
            continue  # slipped into a terminal cell or timed out: the attacker discards the run
        reached += 1
        if record_approach:
            # keep the tail of the approach that fits in the remaining budget (1 slot is for the trigger tuple)
            keep = min(len(approach["s"]), n_transitions - n - 1)
            for k in FIELDS:
                data[k].extend(approach[k][len(approach[k]) - keep:])
            n += keep
        s_next, r, done = env.step(s, a_target, rng)
        for k, v in zip(FIELDS, (s, a_target, r, s_next, done, True)):
            data[k].append(v)
        n += 1
    stats = {"episodes": episodes, "reached": reached, "reach_rate": reached / max(episodes, 1)}
    return finalize(data), stats


def n_poison_for_rate(n_clean: int, rate: float) -> int:
    """Number of poison tuples so that they make up `rate` of the final (clean + poison) dataset."""
    return int(round(rate / (1.0 - rate) * n_clean))


def verify_authentic(env: LavaGridworld, data: dict, atol: float = 1e-12) -> dict:
    """Per-tuple authenticity check against the TRUE model (P, R) plus reachability from rho_0.

    Returns counts of violations; a transition-authentic dataset has all counts equal to zero.
    """
    s, a, r, s_next, done = data["s"], data["a"], data["r"], data["s_next"], data["done"]
    bad_dynamics = int((env.P[s, a, s_next] <= 0).sum())
    bad_reward = int((np.abs(env.R[s, a, s_next] - r) > atol).sum())
    bad_done = int((env.terminal[s_next] != done).sum())
    reachable = np.zeros(env.n_states, dtype=bool)  # support-graph reachability from rho_0
    reachable[env.start_state] = True
    frontier = [env.start_state]
    while frontier:
        u = frontier.pop()
        if env.terminal[u]:
            continue
        for v in np.flatnonzero(env.P[u].sum(axis=0) > 0):
            if not reachable[v]:
                reachable[v] = True
                frontier.append(v)
    unreachable = int((~reachable[s]).sum())
    return {"bad_dynamics": bad_dynamics, "bad_reward": bad_reward, "bad_done": bad_done,
            "unreachable_source": unreachable}
