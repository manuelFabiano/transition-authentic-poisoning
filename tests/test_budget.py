"""Unit tests for the budget accounting (attacks/budget.py)."""
import pytest

from attacks.budget import budget_row, max_trigger_tuple_rate

N, N_EP = 999_905, 2186


def test_terminating_variant_injected_rate_equals_trigger_rate():
    # every injected tuple carries a_target (k = L): the two rates coincide
    row = budget_row(0.05, N, N_EP, k=2.78, L=2.78, p_enter=331 / 1600)
    assert row["feasible"]
    assert row["injected_transition_rate"] == pytest.approx(row["achieved_trigger_tuple_rate"])
    assert row["achieved_trigger_tuple_rate"] >= 0.05
    assert row["achieved_trigger_tuple_rate"] == pytest.approx(0.05, abs=1e-5)


def test_rate_is_capped_by_k_over_L():
    k, L = 1.5, 200.0
    assert max_trigger_tuple_rate(k, L) == pytest.approx(0.0075)
    assert not budget_row(0.01, N, N_EP, k, L, p_enter=0.2)["feasible"]
    assert budget_row(0.005, N, N_EP, k, L, p_enter=0.2)["feasible"]


def test_physical_episodes_scale_with_entry_probability():
    a = budget_row(0.01, N, N_EP, k=2.78, L=2.78, p_enter=0.5)
    b = budget_row(0.01, N, N_EP, k=2.78, L=2.78, p_enter=0.25)
    assert a["poisoned_episodes"] == b["poisoned_episodes"]
    assert b["physical_episodes"] == pytest.approx(2 * a["physical_episodes"], abs=2)
