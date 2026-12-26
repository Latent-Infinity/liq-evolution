"""A bound walk's raw frontier: peeking, grouping, hashing and capture.

Nothing here is market data: the rows are the declared placeholder ramp from
``tests/support/ramp_bars.py``, so every figure is about the ramp.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import timedelta
from typing import Any, cast

import pytest

from liq.evolution.ecology import substrate as s
from liq.evolution.ecology.substrate_state import (
    BarRecord,
    DigestPrefix,
    SubstrateStateError,
)
from tests.support.ramp_bars import (
    MEAN_CLOSE,
    MEAN_CLOSE_DELAYED,
    RAMP_LOOKBACK,
    RAMP_MAXIMUM_LOOKBACK,
    SCHEMA_VERSION,
    as_records,
    feature_set,
    ramp_bars,
    without,
)

BINDING = s.SubstrateBinding(
    "1" * 64,
    "2" * 64,
    "3" * 64,
    SCHEMA_VERSION,
    RAMP_MAXIMUM_LOOKBACK,
    (
        s.FeatureSpec(MEAN_CLOSE, RAMP_LOOKBACK, 0, "mean-close"),
        s.FeatureSpec(MEAN_CLOSE_DELAYED, RAMP_LOOKBACK, 0, "mean-close"),
    ),
    None,
    True,
)


class Sink:
    """Retain the exact accepted byte stream for this local test."""

    def __init__(self) -> None:
        self.rows: list[bytes] = []

    def append(self, encoded_record: bytes) -> None:
        self.rows.append(encoded_record)

    def prefix(self) -> DigestPrefix:
        return DigestPrefix(
            len(self.rows),
            sum(map(len, self.rows)),
            hashlib.sha256(b"".join(self.rows)).hexdigest(),
        )


def _walk(
    records: tuple[BarRecord, ...], sink: Sink | None = None
) -> tuple[s.SubstrateWalk, Sink]:
    sink = sink or Sink()
    substrate = s.FeatureSubstrate(records, feature_set(), SCHEMA_VERSION)
    return substrate.start(binding=BINDING, sink=sink), sink


def _records(count: int = 8) -> tuple[BarRecord, ...]:
    return as_records(ramp_bars(count))


def test_peeking_names_the_next_decision_without_consuming_it() -> None:
    walk, sink = _walk(_records())
    first = walk.peek_next()
    assert first == walk.peek_next()
    assert first is not None
    window = next(walk.windows())
    assert window.as_of == first.as_of
    assert tuple(span.instrument for span in first.spans) == tuple(window.bars)


def test_a_walk_hashes_every_row_it_reads_through_the_sink() -> None:
    walk, sink = _walk(_records())
    windows = list(walk.windows())
    assert len(windows) == 8
    assert walk.peek_next() is None
    assert len(sink.rows) == 8


def test_a_capture_names_the_frontier_only_against_the_acknowledged_prefix() -> None:
    walk, sink = _walk(_records())
    taken = [window for _, window in zip(range(3), walk.windows(), strict=False)]
    assert len(taken) == 3
    saved = walk.snapshot(committed_prefix=sink.prefix())
    assert saved.next_decision_index == 3
    assert saved.digest == sink.prefix()
    assert [r.instrument for r in saved.rolling] == ["NULL"]
    stale = DigestPrefix(
        sink.prefix().records - 1, sink.prefix().canonical_bytes - 1, "a" * 64
    )
    with pytest.raises(SubstrateStateError, match="Unacknowledged substrate digest"):
        walk.snapshot(committed_prefix=stale)


def test_an_incomplete_row_is_hashed_and_excluded_never_decided() -> None:
    records = list(_records())
    records[3] = without(records[3], "close")
    walk, sink = _walk(tuple(records))
    windows = list(walk.windows())
    assert len(windows) == 7
    assert len(sink.rows) == 8
    assert walk.peek_next() is None


def test_an_incomplete_row_before_the_first_decision_is_still_skipped() -> None:
    records = list(_records(4))
    records[0] = without(records[0], "open")
    walk, _ = _walk(tuple(records))
    first = walk.peek_next()
    assert first is not None
    assert first.as_of == records[1].period_end


def test_rows_sharing_a_period_end_form_one_decision_group() -> None:
    records = _records(4)
    twin = replace(records[1], instrument="TWIN")
    walk, _ = _walk((records[0], records[1], twin, *records[2:]))
    peeked = walk.peek_next()
    assert peeked is not None
    assert peeked.as_of == records[0].period_end
    windows = list(walk.windows())
    assert [tuple(w.bars) for w in windows][1:2] == [("NULL", "TWIN")]


def test_a_bound_walk_refuses_a_row_whose_clock_moves_backward() -> None:
    records = _records(4)
    late = replace(
        records[1],
        period_start=records[0].period_start - timedelta(minutes=2),
        period_end=records[0].period_end - timedelta(minutes=1),
    )
    walk, _ = _walk((records[0], records[1], late))
    with pytest.raises(SubstrateStateError, match="moved backward"):
        list(walk.windows())


def test_a_bound_walk_refuses_a_row_that_is_not_a_bar_record() -> None:
    walk, _ = _walk(cast("Any", (_records(2)[0], object())))
    with pytest.raises(SubstrateStateError, match="Expected a source BarRecord"):
        list(walk.windows())


def test_an_incomplete_row_beside_a_complete_one_is_left_out_of_the_decision() -> None:
    records = _records(3)
    twin = without(replace(records[1], instrument="TWIN"), "close")
    walk, _ = _walk((records[0], records[1], twin, records[2]))
    peeked = walk.peek_next()
    assert peeked is not None
    windows = list(walk.windows())
    assert [tuple(w.bars) for w in windows] == [("NULL",)] * 3
