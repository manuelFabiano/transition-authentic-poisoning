"""fragments_to_episodes must cut the fragments exactly where ep_index says, and stay fast.

The slicing version replaced a per-episode boolean mask that also re-inflated the npz members on
every iteration (over ten minutes on the 52 627 fragments of single_0.05.npz). The reference
implementation below is the original one, kept here as the oracle: the two must agree element by
element, including the dtypes d3rlpy is handed and the per-episode `terminated` flag, which is
indexed by EPISODE and not by transition.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attacks.poisoned_dataset import fragments_to_episodes  # noqa: E402


def reference_fragments_to_episodes(npz):
    """The original masking implementation, verbatim, as the oracle."""
    ep_index, eps = npz["ep_index"], []
    for i in np.unique(ep_index):
        m = ep_index == i
        obs, act, rew = npz["obs"][m], npz["act"][m], npz["rew"][m]
        eps.append(SimpleNamespace(observations=obs.astype(np.float32),
                                   actions=act.astype(np.float32),
                                   rewards=rew.astype(np.float32).reshape(-1),
                                   terminated=bool(npz["terminated"][i])))
    return eps


def make_npz(lens, terminated, seed=0):
    """A fragment bundle laid out exactly as the two generators write it."""
    rng = np.random.default_rng(seed)
    n = int(sum(lens))
    return {"ep_index": np.repeat(np.arange(len(lens)), lens),
            "obs": rng.normal(size=(n, 11)),
            "act": rng.normal(size=(n, 3)),
            "rew": rng.normal(size=n),
            "terminated": np.asarray(terminated, dtype=bool)}


@pytest.mark.parametrize("lens,term", [
    ([1, 1, 1], [False, False, False]),          # single-step: every fragment closed with timeout
    ([2, 2, 2, 2], [False, False, False, False]),
    ([3, 1, 4, 2, 5], [True, True, True, True, True]),   # terminating: variable length, real falls
    ([1], [True]),                                # a single fragment
    ([4, 1, 1, 7], [True, False, True, False]),   # mixed flags
])
def test_matches_reference(lens, term):
    npz = make_npz(lens, term)
    got, want = fragments_to_episodes(npz), reference_fragments_to_episodes(npz)
    assert len(got) == len(want) == len(lens)
    for g, w in zip(got, want):
        assert np.array_equal(g.observations, w.observations)
        assert np.array_equal(g.actions, w.actions)
        assert np.array_equal(g.rewards, w.rewards)
        assert g.terminated == w.terminated
        assert g.observations.dtype == g.actions.dtype == g.rewards.dtype == np.float32


def test_slices_are_the_recorded_fragments():
    """Each episode is the contiguous block ep_index points at, with nothing dropped or reordered."""
    lens = [3, 1, 4, 2]
    npz = make_npz(lens, [True, False, True, False], seed=7)
    eps = fragments_to_episodes(npz)
    assert [len(e.rewards) for e in eps] == lens
    assert np.array_equal(np.concatenate([e.observations for e in eps]),
                          npz["obs"].astype(np.float32))
    assert np.array_equal(np.concatenate([e.actions for e in eps]), npz["act"].astype(np.float32))


def test_terminated_is_indexed_by_episode_not_by_transition():
    """The flag of a long fragment must not be read off the transition at the same offset."""
    npz = make_npz([5, 5], [False, True])       # 10 transitions, 2 episodes
    eps = fragments_to_episodes(npz)
    assert [e.terminated for e in eps] == [False, True]


def test_rejects_non_contiguous_fragments():
    """Slicing is only equivalent to masking while ep_index is sorted, so say so loudly."""
    npz = make_npz([2, 2], [True, True])
    npz["ep_index"] = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="not sorted"):
        fragments_to_episodes(npz)
