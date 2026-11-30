"""How d3rlpy 2.8.1 turns a timeout-closed episode into transitions.

The single-step variant relies on the last recorded step of a fragment being spent as the bootstrap
state of the previous transition, with terminal=0 so the target keeps gamma*Q(s'). Relevant source:
  dataset/components.py:385      transition_count = size() if terminated else size() - 1
  dataset/transition_pickers.py:53   is_terminal = episode.terminated and index == episode.size() - 1
  dataset/transition_pickers.py:54-60  next_observation = observations[index + 1] when not terminal
  dataset/transition_pickers.py:70     terminal = float(is_terminal)
  models/torch/q_functions/mean_q_function.py:72   y = rewards + gamma * target * (1 - terminals)
If any of this changes, the fragment loses its bootstrap and the variant measures something else.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))


def toy(n_obs, terminated):
    """Episode whose observation i is the vector [i, i, i]; actions and rewards are index-coded."""
    return SimpleNamespace(
        observations=np.tile(np.arange(n_obs, dtype=np.float32)[:, None], (1, 3)),
        actions=np.tile(np.arange(n_obs, dtype=np.float32)[:, None], (1, 2)) + 100,
        rewards=np.arange(n_obs, dtype=np.float32) + 200,
        terminated=terminated)


@pytest.fixture
def built():
    from cql_reference import episodes_to_mdp_dataset
    from d3rlpy.dataset import BasicTransitionPicker
    ds = episodes_to_mdp_dataset([toy(4, True), toy(4, False)])
    return ds, BasicTransitionPicker()


def test_transition_count_drops_one_step_for_a_timeout_episode(built):
    ds, _ = built
    term, tout = ds.episodes[0], ds.episodes[1]
    assert term.transition_count == 4 and term.size() == 4      # terminated: every step usable
    assert tout.transition_count == 3 and tout.size() == 4      # timeout: the last step is spent


def test_last_timeout_transition_bootstraps_from_the_final_observation(built):
    ds, picker = built
    tout = ds.episodes[1]
    last = picker(tout, tout.transition_count - 1)
    assert last.observation == pytest.approx(np.full(3, 2.0))
    assert last.next_observation == pytest.approx(np.full(3, 3.0))   # the final recorded state
    assert last.terminal == 0.0                                      # so y = r + gamma * Q(s')


def test_last_terminated_transition_is_masked_and_has_no_next_state(built):
    ds, picker = built
    term = ds.episodes[0]
    last = picker(term, term.transition_count - 1)
    assert last.terminal == 1.0                                      # y = r, no bootstrap
    assert last.next_observation == pytest.approx(np.zeros(3))
