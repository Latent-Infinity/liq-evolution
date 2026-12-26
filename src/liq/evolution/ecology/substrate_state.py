"""Portable substrate records; no feature callbacks or live source owners."""

from __future__ import annotations

from dataclasses import dataclass

from liq.evolution.ecology.errors import EcologyError
from liq.evolution.ecology.types import (
    Bar,
    InstrumentId,
    SegmentRole,
    UtcTimestamp,
    _UtcTimestampMixin,
)

BAR_FIELDS = ("open", "high", "low", "close", "volume")


class SubstrateStateError(EcologyError):
    """A portable frontier or its rebound input cannot describe one valid walk."""


@dataclass(frozen=True)
class SegmentBoundary(_UtcTimestampMixin):
    """Where one walk-forward segment begins, and what it is used for.

    Attributes:
        starts_at: The first decision instant inside the segment (UTC). A
            decision point at or after it, and before the next boundary, falls
            in this segment.
        segment_id: Identity the segment is recorded under.
        segment_role: What the segment is used for.
    """

    starts_at: UtcTimestamp
    segment_id: str
    segment_role: SegmentRole

    def __post_init__(self) -> None:
        """Refuse a boundary that names no segment."""
        self._normalize_timestamps("starts_at")
        if not self.segment_id:
            raise ValueError(
                "a walk-forward boundary must name the segment it opens: a "
                "decision point recorded under no identity cannot be attributed "
                "to a training or a held-out period afterwards"
            )


@dataclass(frozen=True)
class BarRecord(_UtcTimestampMixin):
    """One row as a source of bars offers it, before completeness is judged.

    This is deliberately not a :class:`~liq.evolution.ecology.types.Bar`. A
    ``Bar`` exists only for a bar that was complete, so a source that had to
    produce one would have to decide what to do about a missing field before
    anything could record the decision. A record carries the absence through to
    where it is judged and reported.

    Attributes:
        instrument: The instrument the row describes.
        period_start: Inclusive start of the row's period (UTC).
        period_end: Exclusive end of the row's period (UTC); the instant the bar
            would have become complete and readable.
        open: First traded price in the period, or ``None`` where the source had
            none.
        high: Highest traded price, or ``None``.
        low: Lowest traded price, or ``None``.
        close: Last traded price, or ``None``.
        volume: Traded volume, or ``None``.
    """

    instrument: InstrumentId
    period_start: UtcTimestamp
    period_end: UtcTimestamp
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None

    def __post_init__(self) -> None:
        self._normalize_timestamps("period_start", "period_end")

    @property
    def absent_fields(self) -> tuple[str, ...]:
        """Which required fields the source had no value for."""
        return tuple(name for name in BAR_FIELDS if getattr(self, name) is None)

    def completed(self) -> Bar | None:
        """The bar this row describes, or ``None`` where it was never complete."""
        if (
            self.open is None
            or self.high is None
            or self.low is None
            or self.close is None
            or self.volume is None
        ):
            return None
        return Bar(
            instrument=self.instrument,
            period_start=self.period_start,
            period_end=self.period_end,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
        )


@dataclass(frozen=True)
class Exclusion(_UtcTimestampMixin):
    """Something that was not computed, and why it was not.

    An exclusion is an outcome and is reported as one. Nothing here is a
    failure to be recovered from: a bar that was never complete and a feature
    that is not yet warm are both ordinary, and the record exists so a run can
    state how often each happened instead of a reader inferring it from gaps.

    Attributes:
        as_of: The decision instant the exclusion belongs to (UTC).
        instrument: The instrument it concerns.
        feature: The feature excluded, or ``None`` where the whole bar was.
        reason: Stable machine-readable code, compared and counted rather than
            read.
        detail: What was missing, in words. Carries field and feature names
            only — never a value, a payload or anything not safe to log.
    """

    as_of: UtcTimestamp
    instrument: InstrumentId
    feature: str | None
    reason: str
    detail: str

    def __post_init__(self) -> None:
        self._normalize_timestamps("as_of")


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    name: str
    lookback: int
    availability_lag: int
    computation_key: str


@dataclass(frozen=True, slots=True)
class SubstrateBinding:
    source_identity: str
    config_identity: str
    code_identity: str
    feature_schema_version: str
    maximum_lookback: int
    features: tuple[FeatureSpec, ...]
    segments: tuple[SegmentBoundary, ...] | None
    window_carries_across_segments: bool


@dataclass(frozen=True, slots=True)
class DigestPrefix:
    records: int
    canonical_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class FeatureQueue:
    name: str
    values: tuple[tuple[float, UtcTimestamp], ...]


@dataclass(frozen=True, slots=True)
class RollingState:
    instrument: InstrumentId
    bars: tuple[Bar, ...]
    last_period_end: UtcTimestamp
    computed: tuple[FeatureQueue, ...]


@dataclass(frozen=True, slots=True)
class SubstrateSnapshot:
    schema_version: int
    binding: SubstrateBinding
    raw_read_index: int
    digest: DigestPrefix
    next_decision_index: int
    last_yielded_as_of: UtcTimestamp | None
    last_hashed_as_of: UtcTimestamp | None
    source_eof: bool
    pending_group: tuple[BarRecord, ...]
    lookahead: BarRecord | None
    rolling: tuple[RollingState, ...]
    instruments: tuple[InstrumentId, ...]
    exclusions: tuple[Exclusion, ...]


@dataclass(frozen=True, slots=True)
class DecisionSpan:
    instrument: InstrumentId
    period_start: UtcTimestamp
    period_end: UtcTimestamp


@dataclass(frozen=True, slots=True)
class NextDecision:
    as_of: UtcTimestamp
    spans: tuple[DecisionSpan, ...]
