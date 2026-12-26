"""Reject malformed actual metadata without changing the bound lifetime owner."""

from dataclasses import replace

import pytest

from liq.evolution.ecology import agent
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.population_accounts import PopulationAccounts
from tests.facts.test_agent_state import _lifetime_accounts


@pytest.mark.parametrize(
    "fault",
    [
        "recorded-reference",
        "recorded-outcome",
        "opening-equity",
        "permitted",
        "living-set",
    ],
)
def test_actual_lifetime_restore_refuses_nonfinite_and_population_mismatch(
    fault: str,
) -> None:
    owner = _lifetime_accounts()
    original = owner.snapshot()
    population = owner.population
    assert isinstance(population, agent.PopulationState)
    rebound = agent.PopulationState.restored(population.snapshot())
    control = PopulationAccounts.restored(
        original, population=rebound, sizer=owner.sizer, simulator=owner.simulator
    )
    assert control.snapshot() == original
    living = rebound.agent_ids()[0]
    damaged = original
    reason = "STATE"
    if fault == "recorded-reference":
        damaged = replace(
            original, recorded=replace(original.recorded, reference=float("nan"))
        )
    elif fault == "recorded-outcome":
        damaged = replace(
            original,
            recorded=replace(original.recorded, outcomes={living: float("inf")}),
        )
    elif fault == "opening-equity":
        damaged = replace(original, opening_equity=float("nan"))
    elif fault == "permitted":
        damaged = replace(original, permitted=((living, float("inf")),))
        reason = "OWNER"
    else:
        damaged = replace(original, closing=tuple(sorted((*original.closing, living))))
        reason = "OWNER"
    with pytest.raises(StateRefused, match=reason):
        PopulationAccounts.restored(
            damaged, population=rebound, sizer=owner.sizer, simulator=owner.simulator
        )
    assert owner.snapshot() == original
