"""Validate a complete portable substrate graph only at its trust boundary."""

from __future__ import annotations

import math

from liq.evolution.ecology.substrate_bindings import (
    _binding,
    _count,
    _prefix,
    _record,
    _require,
    _utc,
)
from liq.evolution.ecology.substrate_state import (
    Exclusion,
    FeatureQueue,
    RollingState,
    SubstrateSnapshot,
)
from liq.evolution.ecology.types import Bar, UtcTimestamp


def _validate_snapshot(saved: SubstrateSnapshot) -> None:
    """Validate the complete portable graph only at capture/restore boundaries."""
    _require(isinstance(saved, SubstrateSnapshot), "Expected substrate snapshot")
    _require(
        type(saved.schema_version) is int and saved.schema_version == 1,
        "Unsupported substrate schema",
    )
    _binding(saved.binding)
    _prefix(saved.digest)
    _require(
        _count(saved.raw_read_index) and _count(saved.next_decision_index),
        "Invalid absolute counters",
    )
    _require(type(saved.source_eof) is bool, "Invalid raw EOF flag")
    _require(
        all(
            type(v) is tuple
            for v in (
                saved.pending_group,
                saved.rolling,
                saved.instruments,
                saved.exclusions,
            )
        ),
        "Invalid frontier collections",
    )
    _require(
        saved.raw_read_index
        == saved.digest.records
        + len(saved.pending_group)
        + int(saved.lookahead is not None),
        "Raw/hash/prefetch counter mismatch",
    )
    _require(
        saved.next_decision_index <= saved.digest.records,
        "Yielded decisions exceed hashed rows",
    )
    for clock, count in (
        (saved.last_hashed_as_of, saved.digest.records),
        (saved.last_yielded_as_of, saved.next_decision_index),
    ):
        _require((clock is None) == (count == 0), "Clock/count mismatch")
        _require(clock is None or _utc(clock), "Invalid frontier clock")
    _require(
        saved.last_yielded_as_of is None
        or (
            saved.last_hashed_as_of is not None
            and saved.last_yielded_as_of <= saved.last_hashed_as_of
        ),
        "Yield clock exceeds raw hash clock",
    )
    _require(
        not saved.source_eof or saved.lookahead is None, "Raw EOF has unread lookahead"
    )
    pending_time: UtcTimestamp | None = None
    if saved.pending_group:
        for record in saved.pending_group:
            _record(record)
        pending_time = saved.pending_group[0].period_end
        _require(
            all(r.period_end == pending_time for r in saved.pending_group),
            "Mixed pending decision groups",
        )
        _require(
            any(not r.absent_fields for r in saved.pending_group),
            "Pending group has no complete row",
        )
        _require(
            saved.last_hashed_as_of is None or pending_time > saved.last_hashed_as_of,
            "Pending group is already hashed",
        )
    if saved.lookahead is not None:
        _record(saved.lookahead)
        floor = pending_time if pending_time is not None else saved.last_hashed_as_of
        _require(
            floor is None or saved.lookahead.period_end > floor,
            "Lookahead is not a later raw group",
        )
    _require(
        all(isinstance(i, str) and bool(i) for i in saved.instruments),
        "Invalid instrument identity",
    )
    _require(
        len(set(saved.instruments)) == len(saved.instruments),
        "Duplicate instrument identity",
    )
    _require(
        tuple(r.instrument for r in saved.rolling if isinstance(r, RollingState))
        == saved.instruments,
        "Rolling/instrument membership mismatch",
    )
    _require(
        saved.next_decision_index != 0 or not saved.rolling,
        "Rolling state exists before any decision",
    )
    _require(
        saved.digest.records != 0 or not saved.exclusions,
        "Exclusions exist before any hashed row",
    )
    specs = {spec.name: spec for spec in saved.binding.features}
    for state in saved.rolling:
        _require(
            type(state.bars) is tuple
            and 0 < len(state.bars) <= saved.binding.maximum_lookback,
            "Invalid rolling depth",
        )
        previous_end: UtcTimestamp | None = None
        for bar in state.bars:
            _require(isinstance(bar, Bar), "Rolling state requires completed bars")
            _require(
                bar.instrument == state.instrument
                and _utc(bar.period_start)
                and _utc(bar.period_end),
                "Rolling instrument/clock mismatch",
            )
            _require(
                bar.period_start < bar.period_end
                and (previous_end is None or bar.period_start == previous_end),
                "Discontinuous rolling state",
            )
            _require(
                all(
                    type(v) in (float, int) and math.isfinite(v)
                    for v in (bar.open, bar.high, bar.low, bar.close, bar.volume)
                ),
                "Invalid rolling value",
            )
            previous_end = bar.period_end
        _require(
            _utc(state.last_period_end)
            and state.last_period_end == previous_end
            and saved.last_yielded_as_of is not None
            and state.last_period_end <= saved.last_yielded_as_of,
            "Rolling last-clock mismatch",
        )
        _require(type(state.computed) is tuple, "Invalid computed feature queues")
        ordered: list[str] = []
        for queue in state.computed:
            _require(
                isinstance(queue, FeatureQueue) and queue.name in specs,
                "Unknown feature queue",
            )
            spec = specs[queue.name]
            _require(
                queue.name not in ordered and len(state.bars) >= spec.lookback,
                "Duplicate/unwarmed feature queue",
            )
            ordered.append(queue.name)
            _require(
                type(queue.values) is tuple
                and 0 < len(queue.values) <= spec.availability_lag + 1,
                "Invalid feature queue capacity",
            )
            for pair in queue.values:
                _require(
                    type(pair) is tuple and len(pair) == 2,
                    "Invalid feature value/availability pair",
                )
                value, available = pair
                _require(
                    type(value) in (float, int)
                    and math.isfinite(value)
                    and _utc(available),
                    "Invalid executable feature value/availability",
                )
        _require(
            ordered == [name for name in specs if name in ordered],
            "Feature queues out of declaration order",
        )
        _require(
            set(ordered)
            == {
                name for name, spec in specs.items() if len(state.bars) >= spec.lookback
            },
            "Missing warmed feature queue",
        )
    for exclusion in saved.exclusions:
        _require(isinstance(exclusion, Exclusion), "Invalid exclusion record")
        _require(
            _utc(exclusion.as_of)
            and saved.last_hashed_as_of is not None
            and exclusion.as_of <= saved.last_hashed_as_of,
            "Exclusion clock exceeds hashed input",
        )
        _require(
            isinstance(exclusion.instrument, str)
            and bool(exclusion.instrument)
            and (exclusion.feature is None or exclusion.feature in specs),
            "Invalid exclusion membership",
        )
        _require(
            isinstance(exclusion.reason, str)
            and bool(exclusion.reason)
            and isinstance(exclusion.detail, str),
            "Invalid exclusion description",
        )
