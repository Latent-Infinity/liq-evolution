"""A saved allocation is rebound to its accounts whole, or refused for what it contradicts.

Nothing here is market data: the walk is over the declared arithmetic stream S1
in ``tests/support/turnover_stream.py``.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from liq.evolution.ecology import adapters
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.population_accounts import (
    FixedShareAllocation,
    PopulationAccounts,
)
from tests.ecology.test_population_accounts import (
    BAND,
    _fixed_share_run,
    _frozen_aggregator,
    _population,
)
from tests.support import turnover_stream as streams


def _restore(saved, accounts) -> FixedShareAllocation:  # noqa: ANN001
    return FixedShareAllocation.restored(
        saved,
        accounts=accounts,
        aggregator=_frozen_aggregator(),
        risk=adapters.NullPortfolioRisk(),
        band=BAND,
    )


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def _fresh_allocation() -> tuple[FixedShareAllocation, PopulationAccounts]:
    accounts = PopulationAccounts(
        _population(),
        instrument=streams.INSTRUMENT,
        sizer=adapters.NullRiskSizer(),
        simulator=adapters.NullExecutionSimulator(),
        opening_equity=1.0,
    )
    allocation = FixedShareAllocation(
        accounts,
        aggregator=_frozen_aggregator(),
        risk=adapters.NullPortfolioRisk(),
        band=BAND,
    )
    return allocation, accounts


def test_a_completed_allocation_restores_to_its_own_snapshot() -> None:
    _, _, allocation, _, _ = _fixed_share_run()
    saved = allocation.snapshot()
    restored = _restore(saved, allocation._accounts)
    assert restored.ledger == saved.ledger
    assert restored._rows == list(saved.row_history)
    assert restored.weights.agent_ids == saved.weights.agent_ids


def test_an_allocation_that_never_decided_must_still_be_the_opening_one() -> None:
    allocation, accounts = _fresh_allocation()
    saved = allocation.snapshot()
    assert _restore(saved, accounts).ledger == saved.ledger
    other = replace(saved.ledger, _last=replace(saved.ledger._last, sent=0.5))
    with _refused("STATE"):
        _restore(replace(saved, ledger=other), accounts)


def test_decided_history_needs_the_book_account_it_describes() -> None:
    _, _, allocation, _, _ = _fixed_share_run()
    saved = allocation.snapshot()
    held = allocation._accounts
    accounts = PopulationAccounts(
        held.population,
        instrument=held.instrument,
        sizer=held.sizer,
        simulator=held.simulator,
        opening_equity=held.opening_equity,
    )
    with _refused("OWNER"):
        _restore(saved, accounts)


def test_the_history_counts_must_agree() -> None:
    _, _, allocation, _, _ = _fixed_share_run()
    saved = allocation.snapshot()
    with _refused("STATE"):
        _restore(
            replace(saved, row_history=saved.row_history[:-1]), allocation._accounts
        )


@pytest.mark.parametrize("which", ["last", "before"])
def test_both_ledger_lags_must_be_the_rows_the_book_decided(which: str) -> None:
    _, _, allocation, _, _ = _fixed_share_run()
    saved = allocation.snapshot()
    ledger = saved.ledger
    if which == "last":
        ledger = replace(
            ledger, _last=replace(ledger._last, sent=ledger._last.sent + 1)
        )
    else:
        ledger = replace(
            ledger, _before=replace(ledger._before, sent=ledger._before.sent + 1)
        )
    with _refused("STATE"):
        _restore(replace(saved, ledger=ledger), allocation._accounts)
