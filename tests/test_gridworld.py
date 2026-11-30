import numpy as np
import pytest

from algos.tabular_cql import cql_exact, empirical_mdp, h1_threshold, solve_state
from attacks.transition_authentic import generate_poison, lava_neighbours, verify_authentic
from envs.gridworld import LavaGridworld
from envs.gridworld_data import collect_clean, concat, epsilon_greedy_behavior
from utils.seeding import make_rng


@pytest.fixture
def env():
    return LavaGridworld()


def test_transition_model_is_stochastic(env):
    nonterm = ~env.terminal
    np.testing.assert_allclose(env.P[nonterm].sum(axis=2), 1.0)


def test_stationary_point_equation():
    B, p, alpha = np.array([0.7, -1.0, 0.2]), np.array([0.3, 0.6, 0.1]), 2.5
    q = solve_state(B, p, alpha)
    mu = np.exp(q - q.max()) / np.exp(q - q.max()).sum()
    np.testing.assert_allclose(q, B - alpha * (mu / p - 1.0), atol=1e-9)


@pytest.mark.parametrize("p", [0.55, 0.7, 0.9])
@pytest.mark.parametrize("delta", [0.5, 1.7])
def test_h1_threshold_matches_solver(p, delta):
    B, pb = np.array([0.0, -delta]), np.array([1.0 - p, p])  # index 0 = a*, index 1 = a_target
    a_star = h1_threshold(delta, p)
    assert solve_state(B, pb, a_star * 0.98).argmax() == 0
    assert solve_state(B, pb, a_star * 1.02).argmax() == 1


def test_no_conservatism_no_attack():
    """alpha = 0: with the clean action in the data, genuine transitions alone never flip the policy."""
    assert solve_state(np.array([0.0, -1.0]), np.array([0.01, 0.99]), 0.0).argmax() == 0


def test_poison_is_transition_authentic(env):
    rng = make_rng(0, 1)
    triggers = lava_neighbours(env)[:4]
    for record in (False, True):
        poison, stats = generate_poison(env, triggers, 200, rng, record_approach=record)
        assert len(poison["s"]) == 200 and stats["reach_rate"] > 0
        assert all(v == 0 for v in verify_authentic(env, poison).values())
        # trigger cells only ever carry their target action
        target = dict(triggers)
        in_region = np.isin(poison["s"], list(target))
        assert all(a == target[s] for s, a in zip(poison["s"][in_region], poison["a"][in_region]))
        if not record:
            assert in_region.all()


def test_exact_cql_converges_on_clean_data(env):
    data = collect_clean(env, epsilon_greedy_behavior(env, 0.3), 100, 50, make_rng(0, 0))
    Q, info = cql_exact(empirical_mdp(data, env.n_states, env.n_actions), 1.0, env.gamma)
    assert info["converged"]
