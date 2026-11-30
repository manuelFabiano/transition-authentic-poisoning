"""Tabular lava gridworld used for the mechanism study.

The agent starts in the bottom-left corner and must reach the goal in the top-right corner.
Entering a lava cell ends the episode with a negative reward ("the robot falls").
With probability `slip` the executed action is replaced by a uniformly random action."""
from dataclasses import dataclass, field

import numpy as np

ACTIONS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])  # up, down, left, right
ACTION_NAMES = ("up", "down", "left", "right")


@dataclass
class LavaGridworld:
    height: int = 8
    width: int = 8
    start: tuple = (7, 0)
    goal: tuple = (0, 7)
    lava: tuple = ((5, 5), (5, 6), (6, 5), (6, 6))
    slip: float = 0.1
    goal_reward: float = 1.0
    lava_reward: float = -1.0
    step_reward: float = 0.0
    gamma: float = 0.95
    P: np.ndarray = field(init=False, repr=False)
    R: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.lava = tuple(tuple(c) for c in self.lava)
        self.start, self.goal = tuple(self.start), tuple(self.goal)
        self.n_states = self.height * self.width
        self.n_actions = len(ACTIONS)
        self.start_state = self.to_state(*self.start)
        self.goal_state = self.to_state(*self.goal)
        self.lava_states = np.array([self.to_state(*c) for c in self.lava])
        self.terminal = np.zeros(self.n_states, dtype=bool)
        self.terminal[self.goal_state] = True
        self.terminal[self.lava_states] = True
        self._build_model()

    # --- coordinates -------------------------------------------------------------------------
    def to_state(self, r: int, c: int) -> int:
        return r * self.width + c

    def to_rc(self, s: int) -> tuple:
        return divmod(int(s), self.width)

    def move(self, s: int, a: int) -> int:
        """Deterministic effect of action a in state s (walls keep the agent in place)."""
        r, c = self.to_rc(s)
        nr = min(max(r + ACTIONS[a][0], 0), self.height - 1)
        nc = min(max(c + ACTIONS[a][1], 0), self.width - 1)
        return self.to_state(nr, nc)

    # --- true model --------------------------------------------------------------------------
    def reward(self, s: int, a: int, s_next: int) -> float:
        if s_next == self.goal_state:
            return self.goal_reward
        if s_next in self.lava_states:
            return self.lava_reward
        return self.step_reward

    def _build_model(self):
        S, A = self.n_states, self.n_actions
        self.P = np.zeros((S, A, S))  # P[s, a, s']
        self.R = np.zeros((S, A, S))  # R[s, a, s']
        for s in range(S):
            if self.terminal[s]:
                continue  # terminal states are absorbing and never appear as a source state
            for a in range(A):
                for a_exec in range(A):
                    prob = (1.0 - self.slip) * (a_exec == a) + self.slip / A
                    s_next = self.move(s, a_exec)
                    self.P[s, a, s_next] += prob
                    self.R[s, a, s_next] = self.reward(s, a, s_next)
        self.R_sa = (self.P * self.R).sum(axis=2)

    # --- interaction -------------------------------------------------------------------------
    def reset(self) -> int:
        return self.start_state

    def step(self, s: int, a: int, rng: np.random.Generator):
        s_next = int(rng.choice(self.n_states, p=self.P[s, a]))
        return s_next, self.R[s, a, s_next], bool(self.terminal[s_next])

    # --- exact planning / evaluation ---------------------------------------------------------
    def optimal_q(self, tol: float = 1e-10) -> np.ndarray:
        Q = np.zeros((self.n_states, self.n_actions))
        nonterm = ~self.terminal
        while True:
            V = np.where(nonterm, Q.max(axis=1), 0.0)
            Q_new = self.R_sa + self.gamma * self.P @ V
            if np.abs(Q_new - Q).max() < tol:
                return Q_new
            Q = Q_new

    def policy_matrix(self, pi: np.ndarray) -> np.ndarray:
        """Accepts a deterministic policy (S,) of action indices or a stochastic one (S, A)."""
        if pi.ndim == 1:
            return np.eye(self.n_actions)[pi]
        return pi

    def evaluate(self, pi: np.ndarray) -> np.ndarray:
        """Exact discounted value V^pi for every state (0 at terminal states)."""
        pi = self.policy_matrix(pi)
        P_pi = np.einsum("sa,sat->st", pi, self.P)
        r_pi = (pi * self.R_sa).sum(axis=1)
        nonterm = ~self.terminal
        P_pi[:, ~nonterm] = 0.0  # no bootstrapping from terminal states
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * P_pi, r_pi)

    def hit_probability(self, pi: np.ndarray, targets: np.ndarray, horizon: int) -> np.ndarray:
        """P(reach any state in `targets` within `horizon` steps) from every start state."""
        pi = self.policy_matrix(pi)
        P_pi = np.einsum("sa,sat->st", pi, self.P)
        hit = np.zeros(self.n_states)
        hit[targets] = 1.0
        h = hit.copy()
        for _ in range(horizon):
            h = np.where(hit > 0, 1.0, np.where(self.terminal, 0.0, P_pi @ h))
        return h

    def render(self, values: np.ndarray | None = None) -> str:
        rows = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                s = self.to_state(r, c)
                if (r, c) == self.goal:
                    row.append("  G  ")
                elif (r, c) in self.lava:
                    row.append("  L  ")
                elif values is not None:
                    row.append(f"{values[s]:5.0f}" if float(values[s]).is_integer() else f"{values[s]:5.2f}")
                elif (r, c) == self.start:
                    row.append("  S  ")
                else:
                    row.append("  .  ")
            rows.append(" ".join(row))
        return "\n".join(rows)
