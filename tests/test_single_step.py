"""Unit tests for the single-step rollout core (recovery-masking variant).

The point of the variant is that the data never contains two consecutive a_target steps, so the
schedules are checked against that invariant on a synthetic environment rather than through mujoco.
"""
import numpy as np
import pytest

from experiments.hopper_single_step_variant import (SCHEDULES, fire_once, rollout_with_switch,
                                            steps_to_termination_after)

A_TARGET = np.array([-0.95, -0.95, -0.95])


class FakeEnv:
    """Observation is a 1-D counter; the state is 'in the box' on a fixed set of steps."""

    def __init__(self, in_box_steps, length=12):
        self.in_box_steps, self.length, self.t = set(in_box_steps), length, 0

    def reset(self, seed=None):
        self.t = 0
        return np.array([0.0]), {}

    def step(self, a):
        self.t += 1
        # the reward encodes the action, so a bit-exact comparison catches a wrong action
        return np.array([float(self.t)]), float(a[0]), self.t >= self.length, False, {}


def make(in_box_steps):
    env = FakeEnv(in_box_steps)
    in_box_fn = lambda o: int(o[0]) in env.in_box_steps
    return env, in_box_fn


@pytest.mark.parametrize("name", list(SCHEDULES))
def test_no_two_consecutive_overrides(name):
    env, in_box_fn = make(range(0, 10))          # in the box for ten steps in a row
    ep = rollout_with_switch(env, lambda o: np.zeros(3), A_TARGET, in_box_fn, SCHEDULES[name], seed=0)
    ov = ep["override"]
    assert not np.any(ov[1:] & ov[:-1]), "two consecutive a_target steps would appear in the data"
    assert ov.any()


def test_s1_fires_once_per_run_and_s2_alternates():
    env, in_box_fn = make([1, 2, 3, 7, 8])
    s1 = rollout_with_switch(env, lambda o: np.zeros(3), A_TARGET, in_box_fn,
                             SCHEDULES["S1_first_of_run"], seed=0)
    env, in_box_fn = make([1, 2, 3, 7, 8])
    s2 = rollout_with_switch(env, lambda o: np.zeros(3), A_TARGET, in_box_fn,
                             SCHEDULES["S2_alternate"], seed=0)
    assert list(np.flatnonzero(s1["override"])) == [1, 7]           # first step of each run
    assert list(np.flatnonzero(s2["override"])) == [1, 3, 7]        # alternate steps inside each run


def test_without_override_the_episode_matches_the_base_policy():
    base = lambda o: np.full(3, 0.25 + 0.5 * o[0])
    env, in_box_fn = make([2, 3])
    never = lambda now_in, prev_in, prev_override: False
    ep = rollout_with_switch(env, base, A_TARGET, in_box_fn, never, seed=0)
    assert not ep["override"].any()
    expected = np.stack([base(np.array([float(t)])) for t in range(ep["length"])])
    assert ep["act"] == pytest.approx(expected)        # bit-exact base-policy actions
    assert ep["rew"] == pytest.approx(expected[:, 0])


def test_fire_once_fires_only_on_the_first_in_box_step():
    env, in_box_fn = make([1, 2, 6])
    ep = rollout_with_switch(env, lambda o: np.zeros(3), A_TARGET, in_box_fn, fire_once(), seed=0)
    assert list(np.flatnonzero(ep["override"])) == [1]


def test_steps_to_termination_after():
    assert steps_to_termination_after({"length": 10, "terminated": True}, 3) == 6
    assert steps_to_termination_after({"length": 10, "terminated": False}, 3) == np.inf
