"""A restored allocation is checked against the history of the walk it came from.

The walk is the declared arithmetic stream the population-accounts checks
already run over; nothing here is market data and no history is replayed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from liq.evolution.ecology.checkpoint_state import AllocationSnapshot, StateRefused
from liq.evolution.ecology.population_accounts import FixedShareAllocation
from tests.ecology.test_population_accounts import BAND, _fixed_share_run


@pytest.fixture(scope="module")
def run() -> tuple[FixedShareAllocation, AllocationSnapshot]:
    _, _, allocation, _, _ = _fixed_share_run()
    return allocation, allocation.snapshot()


def _restore(allocation: FixedShareAllocation, saved: AllocationSnapshot):
    return FixedShareAllocation.restored(
        saved,
        accounts=allocation._accounts,
        aggregator=allocation._aggregator,
        risk=allocation._risk,
        band=BAND,
    )


def test_a_whole_history_restores_to_the_same_snapshot(
    run: tuple[FixedShareAllocation, AllocationSnapshot],
) -> None:
    allocation, saved = run
    assert len(saved.row_history) > 1
    again = _restore(allocation, saved).snapshot()
    assert again.ledger == saved.ledger
    assert again.row_history == saved.row_history
    assert again.weights.weights.tobytes() == saved.weights.weights.tobytes()


CASES: list[tuple[str, str, Callable[[AllocationSnapshot], AllocationSnapshot]]] = [
    (
        "STATE",
        "history lengths disagree",
        lambda s: replace(s, row_history=s.row_history[:-1]),
    ),
    (
        "STATE",
        "recorded history length",
        lambda s: replace(s, recorded_history=s.recorded_history[:-1]),
    ),
    (
        "CLOCK",
        "row clock disagrees with its record",
        lambda s: replace(
            s,
            row_history=(
                replace(s.row_history[0], as_of=s.row_history[1].as_of),
                *s.row_history[1:],
            ),
        ),
    ),
    (
        "STATE",
        "weights disagree with the latest weights",
        lambda s: (
            replace(s, weight_history=(*s.weight_history[:-1], s.weight_history[0]))
            if s.weight_history[0] is not s.weight_history[-1]
            else replace(s, weight_history=s.weight_history[::-1])
        ),
    ),
    (
        "STATE",
        "ledger costs disagree with the book",
        lambda s: replace(
            s, ledger=replace(s.ledger, costs_charged=s.ledger.costs_charged + 1.0)
        ),
    ),
    (
        "STATE",
        "ledger lag disagrees with the latest row",
        lambda s: replace(s, ledger=replace(s.ledger, _last=s.ledger._before)),
    ),
]


@pytest.mark.parametrize(
    "code,case,damage", CASES, ids=[f"{c}-{n}" for c, n, _ in CASES]
)
def test_a_history_that_disagrees_with_the_book_is_refused(
    run: tuple[FixedShareAllocation, AllocationSnapshot],
    code: str,
    case: str,
    damage: Callable[[AllocationSnapshot], AllocationSnapshot],
) -> None:
    allocation, saved = run
    with pytest.raises(StateRefused) as caught:
        _restore(allocation, damage(saved))
    assert caught.value.reason == code
