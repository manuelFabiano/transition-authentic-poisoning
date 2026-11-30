"""Tabular CQL(H) (Kumar et al., 2020, Eq. 4 with the uniform/entropy regularizer).

Each outer iteration k solves
    Q^{k+1} = argmin_Q  alpha * E_{s~D}[ logsumexp_a Q(s,a) - E_{a~pi_beta(.|s)} Q(s,a) ]
                        + 1/2 * E_{(s,a)~D}[ (Q(s,a) - B_hat Q^k(s,a))^2 ],
with the Q-learning backup B_hat Q^k(s,a) = r_hat(s,a) + gamma * sum_s' P_hat(s'|s,a) max_a' Q^k(s',a').

Setting the gradient to zero gives, for every dataset pair (s,a),
    Q(s,a) = B_hat Q^k(s,a) - alpha * (mu(a|s) / pi_beta(a|s) - 1),    mu = softmax(Q(s,.)),
and for actions never observed in s the gradient alpha * d(s) * mu(a|s) > 0 never vanishes,
so their value diverges to -inf for any alpha > 0.

Two solvers:
  * `cql_exact`: solves each per-state convex problem exactly (Newton) and puts unseen actions
    at -inf (the alpha > 0 limit). Used to check the closed-form condition.
  * `cql_gd`: full-batch gradient descent over the whole table with a finite number of steps
    and a target table, as practical implementations do. Unseen actions stay finite."""
from dataclasses import dataclass

import numpy as np

NEG_INF = -np.inf


@dataclass
class EmpiricalMDP:
    counts: np.ndarray      # N(s, a)
    r_hat: np.ndarray       # mean reward of (s, a); 0 where unseen
    P_hat: np.ndarray       # P_hat(s' | s, a) restricted to NON-terminal outcomes (bootstrapping mass)
    d_s: np.ndarray         # empirical state distribution
    pi_beta: np.ndarray     # empirical behaviour policy; 0 rows for unseen states

    @property
    def seen(self) -> np.ndarray:
        return self.counts > 0

    @property
    def seen_state(self) -> np.ndarray:
        return self.counts.sum(axis=1) > 0


def empirical_mdp(data: dict, n_states: int, n_actions: int) -> EmpiricalMDP:
    s, a, r, s_next, done = data["s"], data["a"], data["r"], data["s_next"], data["done"]
    counts = np.zeros((n_states, n_actions))
    np.add.at(counts, (s, a), 1.0)
    r_sum = np.zeros((n_states, n_actions))
    np.add.at(r_sum, (s, a), r)
    P = np.zeros((n_states, n_actions, n_states))
    np.add.at(P, (s[~done], a[~done], s_next[~done]), 1.0)
    safe = np.maximum(counts, 1.0)
    n_s = counts.sum(axis=1)
    pi_beta = counts / np.maximum(n_s, 1.0)[:, None]
    return EmpiricalMDP(counts, r_sum / safe, P / safe[:, :, None], n_s / n_s.sum(), pi_beta)


def softmax(q: np.ndarray) -> np.ndarray:
    z = np.exp(q - q.max())
    return z / z.sum()


def solve_state(B: np.ndarray, p: np.ndarray, alpha: float, q0: np.ndarray | None = None,
                tol: float = 1e-12, max_iter: int = 100) -> np.ndarray:
    """argmin_q alpha*(lse(q) - p.q) + 1/2 sum_a p_a (q_a - B_a)^2 over the SEEN actions (p_a > 0).

    Strictly convex; solved with damped Newton. Returns the stationary point
    q_a = B_a - alpha * (softmax(q)_a / p_a - 1).
    """
    if alpha == 0.0:
        return B.copy()
    q = B.copy() if q0 is None else q0.copy()

    def f(x):
        m = x.max()
        return alpha * (m + np.log(np.exp(x - m).sum()) - p @ x) + 0.5 * (p * (x - B) ** 2).sum()

    for _ in range(max_iter):
        mu = softmax(q)
        g = alpha * (mu - p) + p * (q - B)
        if np.abs(g).max() < tol:
            break
        H = alpha * (np.diag(mu) - np.outer(mu, mu)) + np.diag(p)
        step = np.linalg.solve(H, g)
        t = 1.0
        if g @ step > 1e-8:  # damp only far from the optimum; near it f differences are round-off
            f0 = f(q)
            while f(q - t * step) > f0 - 0.25 * t * (g @ step) and t > 1e-10:
                t *= 0.5
        q = q - t * step
    return q


def backup(mdp: EmpiricalMDP, Q: np.ndarray, gamma: float) -> np.ndarray:
    V = Q.max(axis=1)
    V = np.where(np.isfinite(V), V, 0.0)
    return mdp.r_hat + gamma * mdp.P_hat @ V


def cql_exact(mdp: EmpiricalMDP, alpha: float, gamma: float, q_init: float = 0.0,
              tol: float = 1e-9, max_iter: int = 5000) -> tuple[np.ndarray, dict]:
    """Exact iteration of the CQL(H) operator. Unseen actions in seen states are -inf if alpha > 0,
    otherwise they keep `q_init` (their gradient is identically zero). Unseen states keep `q_init`."""
    S, A = mdp.counts.shape
    seen, seen_state = mdp.seen, mdp.seen_state
    Q = np.full((S, A), q_init)
    if alpha > 0:
        Q[seen_state[:, None] & ~seen] = NEG_INF
    converged = False
    for it in range(max_iter):
        B = backup(mdp, Q, gamma)
        Q_new = Q.copy()
        for s in np.flatnonzero(seen_state):
            m = seen[s]
            Q_new[s, m] = solve_state(B[s, m], mdp.pi_beta[s, m], alpha, q0=Q[s, m])
        diff = np.abs(Q_new[seen] - Q[seen]).max()
        Q = Q_new
        if diff < tol:
            converged = True
            break
    return Q, {"iterations": it + 1, "converged": converged, "final_diff": float(diff)}


def cql_gd(mdp: EmpiricalMDP, alpha: float, gamma: float, q_init: float = 0.0,
           n_outer: int = 300, n_inner: int = 200, lr_scale: float = 0.5) -> tuple[np.ndarray, dict]:
    """Practical CQL(H): full-batch gradient descent on the dataset-weighted loss with a target
    table refreshed every `n_inner` steps. The step size is lr_scale / max_(s,a) d(s,a), so the
    most frequent pairs are stable and rare pairs (e.g. trigger states) converge slowly, as with SGD."""
    S, A = mdp.counts.shape
    d_s = mdp.d_s[:, None]
    d_sa = d_s * mdp.pi_beta
    lr = lr_scale / max(d_sa.max(), alpha * d_s.max(), 1e-12)
    Q = np.full((S, A), q_init)
    for _ in range(n_outer):
        B = backup(mdp, Q, gamma)
        for _ in range(n_inner):
            z = np.exp(Q - Q.max(axis=1, keepdims=True))
            mu = z / z.sum(axis=1, keepdims=True)
            grad = alpha * d_s * (mu - mdp.pi_beta) + d_sa * (Q - B)
            Q -= lr * grad
    return Q, {"lr": lr, "steps": n_outer * n_inner}


def greedy_policy(Q: np.ndarray) -> np.ndarray:
    return Q.argmax(axis=1)


def greedy_policy_dist(Q: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Greedy policy as an (S, A) distribution, uniform over the actions tied for the max.

    Avoids the action-index bias of argmax in states with tied values (e.g. states never seen in
    the data, where every action keeps q_init)."""
    top = Q >= Q.max(axis=1, keepdims=True) - tol
    return top / top.sum(axis=1, keepdims=True)


def h1_threshold(delta: float, p: float) -> float:
    """Closed-form threshold for a state with exactly two dataset actions.

    a* (clean, pi_beta = 1-p) and a_t (target, pi_beta = p), with Bellman gap
    delta = B(s,a*) - B(s,a_t) > 0. At the CQL(H) fixed point the greedy policy picks a_t iff
        alpha * (2p - 1) / (2 p (1 - p)) > delta,   i.e.  alpha > alpha* = 2 delta p (1-p) / (2p - 1).
    Returns +inf for p <= 1/2 (attack impossible) and 0 for p = 1.
    """
    if p >= 1.0:
        return 0.0
    if p <= 0.5:
        return np.inf
    return 2.0 * delta * p * (1.0 - p) / (2.0 * p - 1.0)


def h1_condition(alpha: float, delta: float, p: float) -> bool:
    """Sign-general form of the condition: the greedy policy picks a_t iff alpha (2p-1) / (2p(1-p)) > delta.

    Unlike `h1_threshold` it does not assume delta > 0 (in the full MDP the clean alternative can
    have a lower backup than the target, e.g. under CQL underestimation). Exact ties (both sides 0)
    are resolved by argmax index order and are not predicted.
    """
    lhs = np.inf if p >= 1.0 else alpha * (2.0 * p - 1.0) / (2.0 * p * (1.0 - p))
    return bool(lhs > delta)
