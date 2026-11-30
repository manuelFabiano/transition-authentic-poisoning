"""Unit tests for the trigger-region search.

The box search runs on prefix sums over a grid, so off-by-one errors in the interval bookkeeping
would silently change every reported count: the counts are checked against brute force.
"""
import numpy as np
import pytest

from experiments.hopper_trigger_region import (box_counts, eligible_mask, in_box, interval_pairs,
                                               prefix_counts, runs_of)
from experiments.hopper_target_action import cluster_ci

DIMS = [2, 3, 4]


@pytest.fixture
def grid():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, size=(5000, 6))
    edges = {2: np.linspace(-1, 1, 9), 3: np.linspace(-1, 1, 6), 4: np.linspace(-1, 1, 5)}
    return x, edges


def test_box_counts_match_brute_force(grid):
    x, edges = grid
    H = prefix_counts(x, DIMS, edges)
    iv = [interval_pairs(edges[d], 0.0, 10.0) for d in DIMS]
    (a0, b0), (a1, b1), (a2, b2) = iv
    C = box_counts(H, a0, b0, a1, b1, a2, b2)
    rng = np.random.default_rng(1)
    for _ in range(20):
        i, j, k = (rng.integers(len(a0)), rng.integers(len(a1)), rng.integers(len(a2)))
        box = [(edges[DIMS[0]][a0[i]], edges[DIMS[0]][b0[i]]),
               (edges[DIMS[1]][a1[j]], edges[DIMS[1]][b1[j]]),
               (edges[DIMS[2]][a2[k]], edges[DIMS[2]][b2[k]])]
        assert C[i, j, k] == in_box(x, DIMS, box).sum()


def test_box_counts_cover_the_whole_grid(grid):
    x, edges = grid
    H = prefix_counts(x, DIMS, edges)
    full = box_counts(H, np.array([0]), np.array([len(edges[2]) - 1]), np.array([0]),
                      np.array([len(edges[3]) - 1]), np.array([0]), np.array([len(edges[4]) - 1]))
    assert full[0, 0, 0] == len(x)  # all points are inside the grid


def test_in_box_is_half_open():
    x = np.zeros((3, 5))
    x[:, 2] = [-0.5, 0.0, 0.5]
    box = [(-0.5, 0.5)]
    np.testing.assert_array_equal(in_box(x, [2], box), [True, True, False])


def test_interval_pairs_respect_width_bounds():
    e = np.linspace(0.0, 1.0, 11)
    i, j = interval_pairs(e, 0.2, 0.5)
    w = e[j] - e[i]
    assert w.min() >= 0.2 - 1e-9 and w.max() <= 0.5 + 1e-9
    assert len(i) == sum(11 - k for k in range(2, 6))


def test_eligible_mask_excludes_only_prefall_states():
    R = {"ends_terminal": np.array([True, True, False, False]),
         "steps_to_end": np.array([10, 60, 10, 60])}
    np.testing.assert_array_equal(eligible_mask(R, 50), [False, True, True, True])


def test_runs_of_splits_on_gaps_and_rollout_boundaries():
    seed = np.array([1, 1, 1, 1, 2, 2])
    t = np.array([5, 6, 9, 10, 0, 1])
    idx = np.arange(6)
    np.testing.assert_array_equal(runs_of(idx, seed, t), [0, 0, 1, 1, 2, 2])
    assert len(runs_of(np.zeros(0, dtype=np.int64), seed, t)) == 0


def test_cluster_ci_brackets_the_mean_and_widens_with_clustering():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 2, size=400).astype(float)
    state = np.arange(400)
    mean, ci = cluster_ci(v, state, np.random.default_rng(0), n_boot=2000)
    assert mean == pytest.approx(v.mean())
    assert ci[0] < mean < ci[1]
    # 100 states x 4 identical rollouts: same point estimate, wider interval than 400 independent ones
    clustered = np.repeat(v[:100], 4)
    state_c = np.repeat(np.arange(100), 4)
    mean_c, ci_c = cluster_ci(clustered, state_c, np.random.default_rng(0), n_boot=2000)
    assert ci_c[1] - ci_c[0] > ci[1] - ci[0]
