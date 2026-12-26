"""A saved account is validated whole before any live owner is bound to it.

Nothing here is market data: the records are declared flat figures whose only
job is to carry an owner, a clock and a finite number.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import pytest

from liq.evolution.ecology.account_checkpoint import _validate_account_restore
from liq.evolution.ecology.account_state import AccountEvent
from liq.evolution.ecology.adapters import NullExecutionSimulator
from liq.evolution.ecology.checkpoint_state import (
    AccountSnapshot,
    DecisionCursor,
    StateRefused,
)
from liq.evolution.ecology.step import DecisionStep
from liq.evolution.ecology.types import (
    AccountState,
    Fill,
    NotFilled,
    PositionTarget,
    Rejection,
)

OWNER = "member"
INSTRUMENT = "declared"
T0 = datetime(2001, 1, 1, tzinfo=UTC)
T1 = T0 + timedelta(minutes=1)
SCENARIO = NullExecutionSimulator().cost_provenance().cost_scenario_id


def _state(at: datetime, owner: str = OWNER, **changes: object) -> AccountState:
    base = AccountState(owner, at, 1.0, MappingProxyType({INSTRUMENT: 0.0}), 0.0)
    return replace(base, **changes)


def _valid() -> AccountSnapshot:
    return AccountSnapshot(
        agent_id=OWNER,
        instrument=INSTRUMENT,
        equity=1.0,
        held=0.0,
        charged=0.0,
        cursor=DecisionCursor(1.0, T1),
        pending=PositionTarget(OWNER, INSTRUMENT, 0.0, T1),
        states=(_state(T0), _state(T1)),
        fills=(),
        rejections=(),
        events=(),
    )


def _fill(**changes: object) -> Fill:
    return replace(Fill(OWNER, INSTRUMENT, T1, 0.0, 0.0, 1.0, 0.0, SCENARIO), **changes)


def _not_filled(**changes: object) -> NotFilled:
    return replace(
        NotFilled(OWNER, INSTRUMENT, T1, 0.0, 0.0, "declared", SCENARIO), **changes
    )


def _with(**changes: object) -> Callable[[AccountSnapshot], AccountSnapshot]:
    return lambda s: replace(s, **changes)


CASES: list[tuple[str, str, Callable[[AccountSnapshot], AccountSnapshot]]] = [
    ("PROFILE", "profile name", _with(accounting_profile="native_fifo_ecology_venue")),
    ("PROFILE", "profile version", _with(profile_schema_version=2)),
    ("PROFILE", "native fragment", _with(native_fragment=b"x")),
    ("STATE", "equity", _with(equity=float("nan"))),
    ("STATE", "held", _with(held=float("inf"))),
    ("STATE", "charged", _with(charged=float("-inf"))),
    ("OWNER", "pending owner", _with(pending=PositionTarget("x", INSTRUMENT, 0.0, T1))),
    (
        "OWNER",
        "pending instrument",
        _with(pending=PositionTarget(OWNER, "x", 0.0, T1)),
    ),
    (
        "OWNER",
        "pending exposure",
        _with(pending=PositionTarget(OWNER, INSTRUMENT, float("nan"), T1)),
    ),
    ("CLOCK", "pending without clock", _with(cursor=DecisionCursor(None, None))),
    (
        "CLOCK",
        "pending clock",
        _with(pending=PositionTarget(OWNER, INSTRUMENT, 0.0, T0)),
    ),
    ("OWNER", "state owner", _with(states=(_state(T0, "x"), _state(T1)))),
    ("OWNER", "fill owner", _with(fills=(_fill(agent_id="x"),))),
    (
        "OWNER",
        "rejection owner",
        _with(rejections=(Rejection("x", INSTRUMENT, T1, "r"),)),
    ),
    ("OWNER", "event owner", _with(events=(AccountEvent("x", T1, "learning", T0),))),
    (
        "CLOCK",
        "record after cursor",
        _with(states=(_state(T0), _state(T1 + (T1 - T0)))),
    ),
    ("CLOCK", "states out of order", _with(states=(_state(T1), _state(T0)))),
    (
        "CLOCK",
        "naive clock",
        _with(states=(_state(T0), _state(T1)), cursor=DecisionCursor(1.0, None)),
    ),
    (
        "OWNER",
        "state exposure set",
        _with(states=(_state(T0), _state(T1, exposures=MappingProxyType({"x": 0.0})))),
    ),
    (
        "STATE",
        "state equity",
        _with(states=(_state(T0), _state(T1, equity=float("nan")))),
    ),
    (
        "STATE",
        "state costs",
        _with(states=(_state(T0), _state(T1, costs_charged=float("inf")))),
    ),
    (
        "STATE",
        "state exposure",
        _with(
            states=(
                _state(T0),
                _state(T1, exposures=MappingProxyType({INSTRUMENT: float("nan")})),
            )
        ),
    ),
    (
        "CLOCK",
        "event without a state",
        _with(
            events=(AccountEvent(OWNER, T1, "learning", None),), states=(_state(T0),)
        ),
    ),
    (
        "CLOCK",
        "event consumed clock",
        _with(events=(AccountEvent(OWNER, T1, "learning", None),)),
    ),
    ("STATE", "latest state disagrees", _with(equity=2.0)),
    ("STATE", "fill scenario", _with(fills=(_fill(cost_scenario_id="other"),))),
    ("OWNER", "fill instrument", _with(fills=(_fill(instrument="x"),))),
    ("STATE", "fill figure", _with(fills=(_fill(price=float("nan")),))),
    (
        "STATE",
        "not-filled figure",
        _with(fills=(_not_filled(held_exposure=float("inf")),)),
    ),
]


@pytest.mark.parametrize(
    "code,case,damage", CASES, ids=[f"{c}-{n}" for c, n, _ in CASES]
)
def test_a_damaged_checkpoint_is_refused_with_its_category(
    code: str, case: str, damage: Callable[[AccountSnapshot], AccountSnapshot]
) -> None:
    with pytest.raises(StateRefused) as caught:
        _validate_account_restore(
            damage(_valid()), step=None, simulator=NullExecutionSimulator()
        )
    assert caught.value.reason == code


def test_a_consistent_checkpoint_restores_its_own_cursor() -> None:
    saved = replace(
        _valid(),
        fills=(_fill(), _not_filled()),
        events=(AccountEvent(OWNER, T1, "learning", T0),),
    )
    step = _validate_account_restore(
        saved, step=None, simulator=NullExecutionSimulator()
    )
    assert step.snapshot() == saved.cursor


def test_a_supplied_shared_clock_must_equal_the_saved_cursor() -> None:
    saved = _valid()
    shared = DecisionStep.restored(saved.cursor)
    assert (
        _validate_account_restore(
            saved, step=shared, simulator=NullExecutionSimulator()
        )
        is shared
    )
    other = DecisionStep.restored(DecisionCursor(2.0, T1))
    with pytest.raises(StateRefused) as caught:
        _validate_account_restore(saved, step=other, simulator=NullExecutionSimulator())
    assert caught.value.reason == "CLOCK"
