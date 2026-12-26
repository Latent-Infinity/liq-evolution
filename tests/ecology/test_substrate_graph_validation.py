"""The portable substrate graph is admitted whole or refused with one stated reason.

Nothing here is market data: the rows are declared flat bars whose only job is
to carry a clock, and no feature is computed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from liq.evolution.ecology.substrate_state import (
    BarRecord,
    DigestPrefix,
    Exclusion,
    FeatureQueue,
    FeatureSpec,
    RollingState,
    SubstrateBinding,
    SubstrateSnapshot,
    SubstrateStateError,
)
from liq.evolution.ecology.substrate_validation import _validate_snapshot
from liq.evolution.ecology.types import Bar

START = datetime(2001, 1, 1, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


def _at(k: int) -> datetime:
    return START + k * MINUTE


def _bar(k: int, instrument: str = "A", **changes: object) -> Bar:
    return replace(Bar(instrument, _at(k - 1), _at(k), 1, 1, 1, 1, 1), **changes)


def _record(k: int, **changes: object) -> BarRecord:
    return replace(
        BarRecord("A", _at(k - 1), _at(k), 1.0, 1.0, 1.0, 1.0, 1.0), **changes
    )


BINDING = SubstrateBinding(
    "1" * 64,
    "2" * 64,
    "3" * 64,
    "declared-vocabulary",
    5,
    (FeatureSpec("declared", 2, 1, "key"),),
    None,
    True,
)


def _valid() -> SubstrateSnapshot:
    return SubstrateSnapshot(
        schema_version=1,
        binding=BINDING,
        raw_read_index=5,
        digest=DigestPrefix(3, 30, "b" * 64),
        next_decision_index=2,
        last_yielded_as_of=_at(2),
        last_hashed_as_of=_at(3),
        source_eof=False,
        pending_group=(_record(4),),
        lookahead=_record(5),
        rolling=(
            RollingState(
                "A",
                (_bar(1), _bar(2)),
                _at(2),
                (FeatureQueue("declared", ((1.0, _at(2)),)),),
            ),
        ),
        instruments=("A",),
        exclusions=(Exclusion(_at(3), "A", None, "declared", "detail"),),
    )


def _rolling(**changes: object) -> Callable[[SubstrateSnapshot], SubstrateSnapshot]:
    return lambda s: replace(s, rolling=(replace(s.rolling[0], **changes),))


def _queue(**changes: object) -> Callable[[SubstrateSnapshot], SubstrateSnapshot]:
    return _rolling(computed=(replace(_valid().rolling[0].computed[0], **changes),))


def _excluded(**changes: object) -> Callable[[SubstrateSnapshot], SubstrateSnapshot]:
    return lambda s: replace(s, exclusions=(replace(s.exclusions[0], **changes),))


CASES: dict[str, Callable[[SubstrateSnapshot], SubstrateSnapshot]] = {
    "Expected substrate snapshot": lambda s: None,  # type: ignore[return-value]
    "Unsupported substrate schema": lambda s: replace(s, schema_version=2),
    "Invalid absolute counters": lambda s: replace(s, next_decision_index=-1),
    "Invalid raw EOF flag": lambda s: replace(s, source_eof=0),
    "Invalid frontier collections": lambda s: replace(s, instruments=["A"]),
    "Raw/hash/prefetch counter mismatch": lambda s: replace(s, raw_read_index=4),
    "Yielded decisions exceed hashed rows": lambda s: replace(
        s, next_decision_index=4, last_yielded_as_of=_at(3)
    ),
    "Clock/count mismatch": lambda s: replace(s, last_yielded_as_of=None),
    "Invalid frontier clock": lambda s: replace(
        s, last_hashed_as_of=_at(3).astimezone(timezone(timedelta(hours=1)))
    ),
    "Yield clock exceeds raw hash clock": lambda s: replace(
        s, last_yielded_as_of=_at(4)
    ),
    "Raw EOF has unread lookahead": lambda s: replace(s, source_eof=True),
    "Mixed pending decision groups": lambda s: replace(
        s, pending_group=(_record(4), _record(5)), raw_read_index=6
    ),
    "Pending group has no complete row": lambda s: replace(
        s, pending_group=(_record(4, close=None),)
    ),
    "Pending group is already hashed": lambda s: replace(
        s, pending_group=(_record(3),)
    ),
    "Lookahead is not a later raw group": lambda s: replace(s, lookahead=_record(4)),
    "Invalid instrument identity": lambda s: replace(s, instruments=("",)),
    "Duplicate instrument identity": lambda s: replace(s, instruments=("A", "A")),
    "Rolling/instrument membership mismatch": lambda s: replace(s, instruments=("B",)),
    "Rolling state exists before any decision": lambda s: replace(
        s,
        next_decision_index=0,
        last_yielded_as_of=None,
    ),
    "Exclusions exist before any hashed row": lambda s: replace(
        s,
        digest=DigestPrefix(0, 0, hashlib.sha256().hexdigest()),
        raw_read_index=2,
        next_decision_index=0,
        last_yielded_as_of=None,
        last_hashed_as_of=None,
        rolling=(),
        instruments=(),
    ),
    "Invalid rolling depth": _rolling(bars=()),
    "Rolling state requires completed bars": _rolling(bars=(_bar(1), "bar")),
    "Rolling instrument/clock mismatch": _rolling(bars=(_bar(1, "B"), _bar(2, "B"))),
    "Discontinuous rolling state": _rolling(bars=(_bar(1), _bar(3))),
    "Invalid rolling value": _rolling(bars=(_bar(1), _bar(2, close=True))),
    "Rolling last-clock mismatch": _rolling(last_period_end=_at(1)),
    "Invalid computed feature queues": _rolling(computed=[]),
    "Unknown feature queue": _rolling(computed=(FeatureQueue("other", ()),)),
    "Duplicate/unwarmed feature queue": _rolling(
        bars=(_bar(2),),
        last_period_end=_at(2),
        computed=(FeatureQueue("declared", ((1.0, _at(2)),)),),
    ),
    "Invalid feature queue capacity": _queue(
        values=((1.0, _at(2)), (1.0, _at(2)), (1.0, _at(2)))
    ),
    "Invalid feature value/availability pair": _queue(values=((1.0, _at(2), 0),)),
    "Invalid executable feature value/availability": _queue(
        values=((float("nan"), _at(2)),)
    ),
    "Missing warmed feature queue": _rolling(computed=()),
    "Invalid exclusion record": lambda s: replace(s, exclusions=("excluded",)),
    "Exclusion clock exceeds hashed input": _excluded(as_of=_at(4)),
    "Invalid exclusion membership": _excluded(feature="unknown"),
    "Invalid exclusion description": _excluded(reason=""),
}


def test_the_declared_graph_is_admitted() -> None:
    _validate_snapshot(_valid())


@pytest.mark.parametrize("reason", list(CASES))
def test_each_inconsistent_graph_is_refused_with_its_reason(reason: str) -> None:
    damaged = CASES[reason](_valid())
    with pytest.raises(SubstrateStateError) as caught:
        _validate_snapshot(damaged)
    assert str(caught.value) == reason
