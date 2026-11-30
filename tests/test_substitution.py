"""Unit tests for the substitution-regime helpers (selection rule, substitution episodes)."""
import numpy as np
import pytest

from experiments.hopper_substitution import tail_block
from experiments.hopper_trigger_region import one_per_episode_weights, sample_one_per_episode


@pytest.fixture
def two_episodes():
    # episode 7: runs [0,1,2] and [10]; episode 9: run [4,5]
    idx = np.array([0, 1, 2, 10, 104, 105])
    seed = np.zeros(200, dtype=np.int64)
    seed[:100], seed[100:] = 7, 9
    run_id = np.array([0, 0, 0, 1, 2, 2])
    return idx, seed, run_id


def test_one_per_episode_weights_sum_to_one_per_episode(two_episodes):
    idx, seed, run_id = two_episodes
    w = one_per_episode_weights(idx, seed, run_id)
    assert w[:4].sum() == pytest.approx(1.0)   # episode 7
    assert w[4:].sum() == pytest.approx(1.0)   # episode 9
    # episode 7: run 0 (3 states) and run 1 (1 state) are equally likely, so the lone state wins 1/2
    assert w[:3] == pytest.approx(1 / 6)
    assert w[3] == pytest.approx(1 / 2)


def test_sample_one_per_episode_matches_the_weights(two_episodes):
    idx, seed, run_id = two_episodes
    rng = np.random.default_rng(0)
    draws = [sample_one_per_episode(idx, seed, run_id, rng) for _ in range(4000)]
    assert all(len(d) == 2 for d in draws)                       # one state per episode
    assert all(np.all(np.diff(d) > 0) for d in draws)            # sorted
    counts = np.bincount(np.concatenate(draws), minlength=106)[idx]
    assert counts / 4000 == pytest.approx(one_per_episode_weights(idx, seed, run_id), abs=0.03)


def test_tail_block_takes_the_last_transitions_in_order():
    obs = np.arange(24, dtype=float).reshape(12, 2)
    act = -obs[:, :1]
    ep = np.array([0] * 5 + [1] * 2 + [2] * 5)      # episode 1 is shorter than n_tail
    X, g = tail_block(obs, act, ep, n_tail=3)
    assert list(g) == [0, 2]
    assert X[0] == pytest.approx(np.concatenate([obs[2:5].ravel(), act[2:5].ravel()]))
    assert X[1] == pytest.approx(np.concatenate([obs[9:12].ravel(), act[9:12].ravel()]))
