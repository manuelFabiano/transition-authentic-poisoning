"""Offline dataset collection for the lava gridworld."""
import numpy as np

from envs.gridworld import LavaGridworld

FIELDS = ("s", "a", "r", "s_next", "done", "poison")


def empty_dataset() -> dict:
    return {k: [] for k in FIELDS}


def finalize(data: dict) -> dict:
    dtypes = {"s": int, "a": int, "r": float, "s_next": int, "done": bool, "poison": bool}
    return {k: np.asarray(data[k], dtype=dtypes[k]) for k in FIELDS}


def concat(*datasets: dict) -> dict:
    return {k: np.concatenate([d[k] for d in datasets]) for k in FIELDS}


def epsilon_greedy_behavior(env: LavaGridworld, epsilon: float) -> np.ndarray:
    """pi_beta(a|s): epsilon-greedy w.r.t. Q*, ties broken towards the lowest action index."""
    greedy = env.optimal_q().argmax(axis=1)
    pi = np.full((env.n_states, env.n_actions), epsilon / env.n_actions)
    pi[np.arange(env.n_states), greedy] += 1.0 - epsilon
    return pi


def collect_clean(env: LavaGridworld, pi_beta: np.ndarray, n_episodes: int, horizon: int,
                  rng: np.random.Generator) -> dict:
    data = empty_dataset()
    for _ in range(n_episodes):
        s = env.reset()
        for _ in range(horizon):
            a = int(rng.choice(env.n_actions, p=pi_beta[s]))
            s_next, r, done = env.step(s, a, rng)
            for k, v in zip(FIELDS, (s, a, r, s_next, done, False)):
                data[k].append(v)
            if done:
                break
            s = s_next
    return finalize(data)


def state_action_counts(data: dict, n_states: int, n_actions: int) -> np.ndarray:
    counts = np.zeros((n_states, n_actions))
    np.add.at(counts, (data["s"], data["a"]), 1.0)
    return counts
