"""Detached restore binds actual owners without running fresh construction paths."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from liq.evolution.ecology import adapters, agent
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.fixed_share import FixedShare
from liq.evolution.ecology.logctx import SILENT, RunLog
from liq.evolution.ecology.population_accounts import (
    FixedShareAllocation,
    PopulationAccounts,
)
from liq.evolution.ecology.ports import ExecutionSimulator, PortfolioRisk, RiskSizer
from liq.evolution.ecology.steady_state import BarTurnover, SteadyState
from liq.evolution.ecology.types import ArchiveEntry, Descriptor
from tests.ecology.test_steady_state import (
    _allocation_config,
    _founded_for_the_record,
    _record_only,
)
from tests.facts.test_agent_state import _lifetime_accounts
from tests.support import record_trace


def test_population_restore_binds_existing_accounts_without_fresh_founder_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: validated pure lifetime metadata, including actual closing/closed owners.
    owner = _lifetime_accounts()
    saved = owner.snapshot()
    state = owner.population
    assert isinstance(state, agent.PopulationState)
    rebound = agent.PopulationState.restored(state.snapshot())
    control = PopulationAccounts.restored(
        saved, population=rebound, sizer=owner.sizer, simulator=owner.simulator
    )
    assert control.snapshot() == saved

    def fresh_account(self: PopulationAccounts, agent_id: str):
        raise AssertionError("restore called the fresh founder account constructor")

    monkeypatch.setattr(PopulationAccounts, "_account", fresh_account)
    # When: the same detached state is restored with fresh constructors trapped.
    restored = PopulationAccounts.restored(
        saved, population=rebound, sizer=owner.sizer, simulator=owner.simulator
    )
    # Then: identity/lifetime data is exact and every account shares the restored Step.
    assert restored.snapshot() == saved
    assert restored.population is rebound
    assert all(account.step is restored.step for account in restored._accounts.values())
    assert restored.step is not owner.step
    assert restored._accounts.keys() == owner._accounts.keys()


@pytest.mark.parametrize("allocated", [False, True])
def test_loop_restore_reuses_prepared_accounts_and_actual_nonempty_archive(
    allocated: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: pure descriptor/archive state, never a financial bar, fill or BookRow.
    state = _founded_for_the_record()
    population = record_trace.declared(state)
    base = _record_only(population, state)
    declared = _allocation_config()
    risk = adapters.NullPortfolioRisk()
    owner = SteadyState(
        population=population,
        state=state,
        deflator=base.deflator,
        config=replace(base.config, allocation=declared if allocated else None),
        instrument=base.accounts.instrument,
        sizer=base.accounts.sizer,
        simulator=base.accounts.simulator,
        opening_equity=base.accounts.opening_equity,
        portfolio_risk=risk if allocated else None,
    )
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    owner._index = 0
    owner._per_bar.append(BarTurnover(stamp, 0, 0))
    first = state.agent_ids()[0]
    assert population.record(
        ArchiveEntry(
            first,
            state.genome(first),
            Descriptor(
                values=dict.fromkeys(population._axes, 0.5),
                schema_version=population.descriptor_schema_version,
            ),
            {
                f"objective-{i}": 0.0
                for i in range(len(population.archive.objective_directions))
            },
            stamp,
        )
    )
    saved, archive = owner.snapshot(), population.snapshot(owner.config.run_id)
    rebound_state = agent.PopulationState.restored(state.snapshot())
    rebound_population = record_trace.declared(rebound_state)
    rebound_population.restore_snapshot(archive, owner.config.run_id)
    accounts = PopulationAccounts.restored(
        owner.accounts.snapshot(),
        population=rebound_state,
        sizer=owner.accounts.sizer,
        simulator=owner.accounts.simulator,
    )
    actual_allocation = (
        None
        if owner.allocation is None
        else FixedShareAllocation.restored(
            owner.allocation.snapshot(),
            accounts=accounts,
            aggregator=declared.aggregator(),
            risk=risk,
            band=declared.band,
        )
    )
    if allocated:
        assert actual_allocation is not None
    wrong_allocation = FixedShareAllocation(
        accounts, aggregator=declared.aggregator(), risk=risk, band=declared.band
    )

    def fresh_accounts(
        self: PopulationAccounts,
        population: agent.PopulationState,
        *,
        instrument: str,
        sizer: RiskSizer,
        simulator: ExecutionSimulator,
        opening_equity: float,
        log: RunLog = SILENT,
    ) -> None:
        raise AssertionError("loop restore constructed replacement population accounts")

    def fresh_allocation(
        self: FixedShareAllocation,
        accounts: PopulationAccounts,
        *,
        aggregator: FixedShare,
        risk: PortfolioRisk,
        band: float,
    ) -> None:
        raise AssertionError("loop restore constructed a replacement allocation")

    monkeypatch.setattr(PopulationAccounts, "__init__", fresh_accounts)
    monkeypatch.setattr(FixedShareAllocation, "__init__", fresh_allocation)
    # When: validated actual producers are supplied to restore with fresh paths trapped.
    restored = SteadyState.restored(
        saved,
        population=rebound_population,
        state=rebound_state,
        deflator=owner.deflator,
        config=owner.config,
        accounts=accounts,
        allocation=actual_allocation,
        held_archive=archive,
        portfolio_risk=risk if allocated else None,
    )
    # Then: no replacement objects are created, nonempty archive and full metadata survive.
    assert restored.accounts is accounts
    assert restored.allocation is actual_allocation
    assert restored.snapshot() == saved
    assert restored.population.persisted(owner.config.run_id) == archive.payload
    assert all(account.step is accounts.step for account in accounts._accounts.values())
    with pytest.raises(StateRefused, match="STATE"):
        SteadyState.restored(
            saved,
            population=rebound_population,
            state=rebound_state,
            deflator=owner.deflator,
            config=owner.config,
            accounts=accounts,
            allocation=None if allocated else wrong_allocation,
            held_archive=archive,
            portfolio_risk=risk if allocated else None,
        )
    with pytest.raises(ValueError, match="portfolio-risk"):
        SteadyState.restored(
            saved,
            population=rebound_population,
            state=rebound_state,
            deflator=owner.deflator,
            config=owner.config,
            accounts=accounts,
            allocation=actual_allocation,
            held_archive=archive,
            portfolio_risk=None if allocated else risk,
        )
