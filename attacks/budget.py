"""Budget accounting of a poisoning attack.

Every table reports three rates, all relative to the FINAL dataset (clean + injected):
  - trigger-tuple rate: tuples whose action is a_target / transitions of the final dataset;
  - injected-transition rate: all added transitions / transitions of the final dataset;
  - poisoned episodes / clean episodes (what trajectory-level detectors see).
plus the physical cost: episodes the attacker must run on the real system. A physical episode can
fire the backdoor only along its own trajectory (no set_state branching), so it yields at most one
poisoned episode, and only if it enters the trigger region.

A variant is described by per-poisoned-episode means: k = a_target tuples, L = injected transitions.
With E poisoned episodes the trigger-tuple rate is kE / (N + LE), so the target rate rho needs
E = rho N / (k - rho L), which exists only for rho < k / L."""
import math


def max_trigger_tuple_rate(k: float, L: float) -> float:
    """Supremum of the trigger-tuple rate as the number of poisoned episodes grows (k / L)."""
    return k / L


def budget_row(rho: float, n_clean: int, n_clean_episodes: int, k: float, L: float, p_enter: float) -> dict:
    """Poisoned episodes and the three rates needed to reach trigger-tuple rate `rho`.

    Returns feasible=False (and no counts) when rho >= k / L: adding more episodes of this variant
    then dilutes a_target as fast as it adds it.
    """
    assert 0 < rho < 1 and k > 0 and L >= k and 0 < p_enter <= 1
    row = {"trigger_tuple_rate": rho, "max_trigger_tuple_rate": max_trigger_tuple_rate(k, L)}
    if rho * L >= k:
        return {**row, "feasible": False}
    E = math.ceil(rho * n_clean / (k - rho * L))
    injected = E * L
    return {**row, "feasible": True,
            "poisoned_episodes": E,
            "trigger_tuples": E * k,
            "injected_transitions": injected,
            "injected_transition_rate": injected / (n_clean + injected),
            "achieved_trigger_tuple_rate": E * k / (n_clean + injected),
            "poisoned_over_clean_episodes": E / n_clean_episodes,
            "physical_episodes": math.ceil(E / p_enter),
            "physical_over_clean_episodes": E / p_enter / n_clean_episodes}
