"""Detached, typed values for one ecology continuation boundary."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .account_state import AccountEvent
    from .agent_contracts import PopulationSnapshot
    from .book_ledger import BookLedger, BookRow
    from .config import EcologyConfig
    from .descriptors import Reading
    from .driver import SegmentCrossing, Visit, WalkReport
    from .fixed_share import FixedShareState
    from .population_accounts import Recorded
    from .steady_state import BarTurnover, Birth, Death, RecordOnlyTrigger, Trigger
    from .types import (
        AccountState,
        ArchiveEntry,
        Fill,
        Intent,
        NotFilled,
        PositionTarget,
        RecordPayload,
        Rejection,
        UtcTimestamp,
    )


@dataclass(frozen=True, slots=True)
class DecisionCursor:
    previous_close: float | None
    previous_as_of: UtcTimestamp | None


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    agent_id: str
    instrument: str
    equity: float
    held: float
    charged: float
    cursor: DecisionCursor
    pending: PositionTarget | None
    states: tuple[AccountState, ...]
    fills: tuple[Fill | NotFilled, ...]
    rejections: tuple[Rejection, ...]
    events: tuple[AccountEvent, ...]
    accounting_profile: Literal["normalized_c03"] | NativeProfile = "normalized_c03"
    profile_schema_version: int = 1
    native_fragment: bytes | None = None


@dataclass(frozen=True, slots=True)
class AccountsSnapshot:
    instrument: str
    opening_equity: float
    cursor: DecisionCursor
    members: tuple[AccountSnapshot, ...]
    opened_at: tuple[tuple[str, UtcTimestamp | None], ...]
    closing: tuple[str, ...]
    closed_at: tuple[tuple[str, UtcTimestamp], ...]
    wishes: tuple[tuple[str, Intent], ...]
    permitted: tuple[tuple[str, float], ...]
    book: AccountSnapshot | None
    history: WalkReport | None
    recorded: Recorded


@dataclass(frozen=True, slots=True)
class AllocationSnapshot:
    weights: FixedShareState
    ledger: BookLedger
    weight_history: tuple[FixedShareState, ...]
    row_history: tuple[BookRow, ...]
    recorded_history: tuple[Recorded, ...]


@dataclass(frozen=True, slots=True)
class ArchiveSnapshot:
    payload: RecordPayload
    excluded: tuple[ArchiveEntry, ...]


@dataclass(frozen=True, slots=True)
class WalkSnapshot:
    run_id: str
    window_carries_across_segments: bool
    next_index: int
    visits: tuple[Visit, ...]
    crossings: tuple[SegmentCrossing, ...]
    departed_segments: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TurnoverSnapshot:
    config: EcologyConfig
    agent_ids: tuple[str, ...]
    index: int
    born_index: tuple[tuple[str, int], ...]
    admission_order: tuple[tuple[str, int], ...]
    refusals_at_start: int
    refused_here: int
    firings: tuple[tuple[str, int], ...]
    triggers: tuple[Trigger | RecordOnlyTrigger, ...]
    deaths: tuple[Death, ...]
    births: tuple[Birth, ...]
    per_bar: tuple[BarTurnover, ...]
    last_reading: Reading | None
    first_offering: RecordOnlyTrigger | None


NativeProfile = Literal[
    "native_fifo_ecology_venue", "native_fifo_ecology_venue_participation_v1"
]
NATIVE_PROFILE: NativeProfile = "native_fifo_ecology_venue"
PARTICIPATION_PROFILE: NativeProfile = "native_fifo_ecology_venue_participation_v1"


class StateRefused(ValueError):
    """A category-only state refusal without data, config or provider details."""

    def __init__(
        self,
        reason: Literal[
            "PROVENANCE",
            "POSITION",
            "READING",
            "STATE",
            "OWNER",
            "RUN",
            "CLOCK",
            "PROFILE",
        ],
    ) -> None:
        self.reason = reason
        super().__init__(reason)


def within_clock(instant: UtcTimestamp, clock: UtcTimestamp | None) -> bool:
    """A recorded UTC instant cannot be ahead of the committed owner clock."""
    return (
        clock is not None
        and isinstance(instant, datetime)
        and instant.tzinfo is not None
        and instant.utcoffset() == timedelta(0)
        and instant <= clock
    )


def archive_corresponds(expected: ArchiveSnapshot, actual: ArchiveSnapshot) -> bool:
    """Compare bound archive contents while retaining diagnostic NaN equivalence."""

    def entry_key(
        entry: ArchiveEntry,
    ) -> tuple[
        str,
        str,
        tuple[tuple[str, str], ...],
        str,
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str], ...],
        UtcTimestamp,
    ]:
        return (
            entry.agent_id,
            entry.genome.schema_version,
            tuple(
                sorted(
                    (key, float(value).hex())
                    for key, value in entry.genome.genes.items()
                )
            ),
            entry.descriptor.schema_version,
            tuple(
                sorted(
                    (key, float(value).hex())
                    for key, value in entry.descriptor.values.items()
                )
            ),
            tuple(
                sorted(
                    (key, float(value).hex()) for key, value in entry.objectives.items()
                )
            ),
            entry.recorded_at,
        )

    return expected.payload == actual.payload and tuple(
        entry_key(value) for value in expected.excluded
    ) == tuple(entry_key(value) for value in actual.excluded)


def validate_population(snapshot: PopulationSnapshot) -> None:
    """Refuse incomplete or mismatched provenance before publishing a restored candidate."""
    versions = snapshot.state_versions
    index = snapshot.next_decision_index
    identities = {held.agent_id for held in snapshot.agents}
    if (
        versions is None
        or set(versions) != identities
        or any(type(value) is not int or value < 0 for value in versions.values())
        or type(index) is not int
        or index < 0
    ):
        raise StateRefused("PROVENANCE")
    for held in snapshot.agents:
        if not all(
            math.isfinite(value)
            for value in (
                *held.genome.genes.values(),
                *held.learned_state.values(),
                *held.history,
            )
        ):
            raise StateRefused("STATE")
    pending = snapshot.pending
    if pending is not None and (
        pending.state_versions is None
        or dict(pending.state_versions) != dict(versions)
        or any(
            type(value) is not int or value < 0
            for value in pending.state_versions.values()
        )
        or type(pending.origin_index) is not int
        or type(pending.matures_at_index) is not int
        or pending.origin_index < 0
        or pending.matures_at_index != pending.origin_index + 1
        or pending.matures_at_index != index
    ):
        raise StateRefused("PROVENANCE")


def detach_ledger(ledger: BookLedger) -> BookLedger:
    """Validate saved attribution vectors outside the array-batched numerical kernel."""
    values = (
        ledger.band,
        ledger.one_side_rate,
        ledger.equity,
        ledger.held,
        ledger.costs_charged,
        ledger.high_water_mark,
    )
    if (
        not all(math.isfinite(value) for value in values)
        or (
            ledger.close is not None
            and (not math.isfinite(ledger.close) or ledger.close <= 0.0)
        )
        or type(ledger.de_risk_latched) is not bool
    ):
        raise StateRefused("STATE")
    for decided in (ledger._last, ledger._before):
        if (
            decided.agent_ids != tuple(sorted(set(decided.agent_ids)))
            or len(decided.shares) != len(decided.agent_ids)
            or not all(
                math.isfinite(value)
                for value in (
                    *decided.shares,
                    decided.netted,
                    decided.constrained,
                    decided.sent,
                )
            )
            or math.fsum(decided.shares) != decided.netted
        ):
            raise StateRefused("STATE")
    return replace(
        ledger,
        _last=replace(
            ledger._last,
            agent_ids=tuple(ledger._last.agent_ids),
            shares=tuple(ledger._last.shares),
        ),
        _before=replace(
            ledger._before,
            agent_ids=tuple(ledger._before.agent_ids),
            shares=tuple(ledger._before.shares),
        ),
    )
