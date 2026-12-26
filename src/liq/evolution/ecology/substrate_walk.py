"""The mutable raw frontier of one fresh or explicitly continuing walk."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from liq.evolution.ecology.substrate_bindings import (
    _check_binding,
    _prefix,
    _record,
    _require,
)
from liq.evolution.ecology.substrate_state import (
    BarRecord,
    DecisionSpan,
    DigestPrefix,
    FeatureQueue,
    NextDecision,
    RollingState,
    SubstrateBinding,
    SubstrateSnapshot,
)
from liq.evolution.ecology.substrate_validation import _validate_snapshot
from liq.evolution.ecology.types import Bar, BarWindow, InstrumentId, UtcTimestamp

if TYPE_CHECKING:
    from liq.evolution.ecology.substrate import FeatureSubstrate, SubstrateReport


@dataclass
class _Rolling:
    """One instrument's held bars and the values computed from them."""

    bars: deque[Bar]
    last_period_end: UtcTimestamp | None = None
    computed: dict[str, deque[tuple[float, UtcTimestamp]]] = field(default_factory=dict)


class RecordSink(Protocol):
    def append(self, encoded_record: bytes) -> None:
        """Accept exactly one canonical record before its digest acknowledgment."""


class SubstrateWalk:
    """Mutable frontier shared by fresh and explicitly continuing source views."""

    def __init__(
        self,
        owner: FeatureSubstrate,
        records: Iterable[BarRecord],
        binding: SubstrateBinding | None,
        sink: RecordSink | None,
    ) -> None:
        self._owner = owner
        self._generation = owner._generation
        self._records = records
        self._iterator: Iterator[BarRecord] | None = None
        self._binding = deepcopy(binding)
        self._features = (
            deepcopy(owner.features) if binding is not None else owner.features
        )
        self._sink = sink
        self._busy = False
        self._raw_read_index = self._records_count = self._canonical_bytes = 0
        self._next_decision_index = 0
        self._last_yielded_as_of: UtcTimestamp | None = None
        self._last_hashed_as_of: UtcTimestamp | None = None
        self._last_read_as_of: UtcTimestamp | None = None
        self._source_eof = False
        self._pending_group: tuple[BarRecord, ...] = ()
        self._lookahead: BarRecord | None = None
        self._held: dict[InstrumentId, _Rolling] = {}

    def _ready(self) -> None:
        if self._binding is not None:
            _require(
                self._owner.features == self._features,
                "Bound feature callback/config changed",
            )
            _check_binding(self._owner, self._binding)
        _require(
            self._generation == self._owner._generation,
            "Substrate view has been superseded",
        )
        _require(
            not self._busy, "Substrate transition failed or is already in progress"
        )

    def require_capture_source(
        self, records: Iterable[BarRecord], sink: RecordSink
    ) -> None:
        """Require the exact original input and sink without invoking either."""
        self._ready()
        _require(
            self._binding is not None
            and records is self._records
            and sink is self._sink,
            "CAPTURE",
        )

    def _read(self) -> BarRecord | None:
        if self._source_eof:
            return None
        if self._iterator is None:
            self._iterator = iter(self._records)
        try:
            record = next(self._iterator)
        except StopIteration:
            self._source_eof = True
            return None
        if self._binding is not None:
            _record(record)
            _require(
                self._last_read_as_of is None
                or record.period_end >= self._last_read_as_of,
                "Raw source time moved backward",
            )
        self._raw_read_index += 1
        self._last_read_as_of = record.period_end
        return record

    def _group(self) -> bool:
        if self._pending_group:
            return True
        first = self._lookahead
        self._lookahead = None
        if first is None:
            first = self._read()
        if first is None:
            return False
        group = [first]
        while (record := self._read()) is not None:
            if record.period_end != first.period_end:
                self._lookahead = record
                break
            group.append(record)
        self._pending_group = tuple(group)
        return True

    def _hash(self, record: BarRecord) -> None:
        encoded = self._owner._encoded_record(record)
        if self._sink is not None:
            self._sink.append(encoded)
        self._owner._digest.update(encoded)
        self._records_count += 1
        self._canonical_bytes += len(encoded)
        self._last_hashed_as_of = record.period_end

    def _prepare(self) -> bool:
        while self._group():
            if any(not record.absent_fields for record in self._pending_group):
                return True
            for record in self._pending_group:
                self._hash(record)
                self._owner._exclude_bar(record)
            self._pending_group = ()
        return False

    def peek_next(self) -> NextDecision | None:
        """Expose only actual next complete clocks; never complete a future raw row."""
        self._ready()
        self._busy = True
        result: NextDecision | None = None
        if self._prepare():
            spans: dict[InstrumentId, DecisionSpan] = {}
            for record in self._pending_group:
                if not record.absent_fields:
                    spans[record.instrument] = DecisionSpan(
                        record.instrument, record.period_start, record.period_end
                    )
            result = NextDecision(
                self._pending_group[0].period_end, tuple(spans.values())
            )
        self._busy = False
        return result

    def windows(self) -> Iterator[BarWindow]:
        """Yield the remaining decisions without resetting this walk's state."""
        while True:
            self._ready()
            self._busy = True
            if not self._prepare():
                self._busy = False
                return
            as_of = self._pending_group[0].period_end
            window = self._owner._consume_group(as_of, self._pending_group, self)
            self._pending_group = ()
            self._next_decision_index += 1
            self._last_yielded_as_of = as_of
            self._busy = False
            yield window

    def snapshot(self, *, committed_prefix: DigestPrefix) -> SubstrateSnapshot:
        """Capture the owned frontier only against an exactly acknowledged prefix."""
        self._ready()
        _require(self._binding is not None, "Legacy walk has no checkpoint binding")
        binding = self._binding
        assert binding is not None
        _prefix(committed_prefix)
        measured = DigestPrefix(
            self._records_count, self._canonical_bytes, self._owner._digest.hexdigest()
        )
        _require(measured == committed_prefix, "Unacknowledged substrate digest prefix")
        rolling: list[RollingState] = []
        for instrument in self._owner._instruments:
            held = self._held[instrument]
            assert held.last_period_end is not None
            rolling.append(
                RollingState(
                    instrument,
                    tuple(held.bars),
                    held.last_period_end,
                    tuple(
                        FeatureQueue(spec.name, tuple(held.computed[spec.name]))
                        for spec in binding.features
                        if spec.name in held.computed
                    ),
                )
            )
        saved = SubstrateSnapshot(
            1,
            binding,
            self._raw_read_index,
            measured,
            self._next_decision_index,
            self._last_yielded_as_of,
            self._last_hashed_as_of,
            self._source_eof,
            self._pending_group,
            self._lookahead,
            tuple(rolling),
            tuple(self._owner._instruments),
            tuple(self._owner._exclusions),
        )
        _validate_snapshot(saved)
        return deepcopy(saved)

    def report(self) -> SubstrateReport:
        self._ready()
        return self._owner.report()
