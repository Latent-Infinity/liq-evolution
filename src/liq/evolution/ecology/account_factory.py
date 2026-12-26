"""Provider-free account construction inputs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from uuid import UUID

from liq.evolution.ecology.account_origin import (
    ActingPoint,
    BookOrigin,
    DepartureOrigin,
    TargetOrigin,
    counter,
)
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.logctx import SILENT, RunLog
from liq.evolution.ecology.ports import BarSource, ExecutionSimulator, RiskSizer
from liq.evolution.ecology.step import DecisionStep
from liq.evolution.ecology.types import AccountState, BarWindow, PositionTarget

if TYPE_CHECKING:
    from liq.evolution.ecology.account_state import _EvaluationAccount
    from liq.evolution.ecology.accounts import IntentFormer
    from liq.evolution.ecology.agent import PopulationState
    from liq.evolution.ecology.checkpoint_state import AccountSnapshot
    from liq.evolution.ecology.driver import WalkCursor


@dataclass(frozen=True, slots=True)
class AccountOpening:
    agent: IntentFormer
    instrument: str
    sizer: RiskSizer
    step: DecisionStep
    opening_equity: float
    log: RunLog = SILENT


def _clock_time(value: datetime | None) -> bool:
    return value is None or (
        type(value) is datetime
        and value.tzinfo is not None
        and value.utcoffset() == timedelta(0)
    )


@dataclass(frozen=True, slots=True)
class AccountClock:
    """The original construction boundary, never a resumed current cursor."""

    initial_native_index: int
    first_period_start: datetime | None
    opened_as_of: datetime | None
    opening_decision_index: int | None
    mapping_identity: str
    opening_at_source_eof: bool

    def __post_init__(self) -> None:
        if (
            not counter(self.initial_native_index)
            or (
                self.opening_decision_index is not None
                and not counter(self.opening_decision_index)
            )
            or not _clock_time(self.first_period_start)
            or not _clock_time(self.opened_as_of)
            or type(self.mapping_identity) is not str
            or not self.mapping_identity
            or type(self.opening_at_source_eof) is not bool
            or (self.opened_as_of is not None and self.opening_decision_index is None)
        ):
            raise StateRefused("CLOCK")
        if self.opening_at_source_eof:
            if (
                self.first_period_start is not None
                or self.opened_as_of is None
                or self.opening_decision_index is None
            ):
                raise StateRefused("CLOCK")
        elif self.first_period_start is None:
            raise StateRefused("CLOCK")


@dataclass(frozen=True, slots=True, repr=False)
class BookExecutionFill:
    """One actual native fill, its original book provenance and USD execution amount."""

    parent_order_id: UUID
    child_order_id: UUID
    fill_id: UUID
    parent_origin: BookOrigin
    signed_quantity: Decimal
    account_currency_price: Decimal
    commission: Decimal


@dataclass(frozen=True, slots=True, repr=False)
class NativeBookExecution:
    """Transient evidence from one actual OPEN view and its committed native delta."""

    owner_id: str
    instrument: str
    decision_index: int
    native_bar_index: int
    period_start: datetime
    period_end: datetime
    source_content_hash: str
    mapping_identity: str
    fx_identity: str
    previous_native_index: int | None
    previous_period_end: datetime | None
    previous_unit_close: Decimal | None
    unit_open: Decimal
    unit_close: Decimal
    prior_quantity: Decimal
    post_quantity: Decimal
    opening_equity: Decimal
    closing_equity: Decimal
    commissions_before: Decimal
    commissions_after: Decimal
    fills: tuple[BookExecutionFill, ...]


@dataclass(frozen=True, slots=True, repr=False)
class AccountBar:
    observation: AccountState
    lifecycle_complete: bool
    native_execution: NativeBookExecution | None


class AccountFactory(Protocol):
    """The explicit native extension; ordinary normalized execution retains None."""

    @property
    def presentation(self) -> ExecutionSimulator:
        """The actual same named-cost provider used for inherited presentation."""
        ...

    def create(
        self, opening: AccountOpening, *, clock: AccountClock
    ) -> _EvaluationAccount: ...

    def restore(
        self, saved: AccountSnapshot, *, opening: AccountOpening, clock: AccountClock
    ) -> _EvaluationAccount: ...

    def advance(
        self, account: _EvaluationAccount, point: ActingPoint, *, closing: bool
    ) -> AccountBar: ...

    def queue(
        self,
        account: _EvaluationAccount,
        target: PositionTarget | None,
        *,
        origin: TargetOrigin,
    ) -> None: ...

    def depart(
        self, account: _EvaluationAccount, *, origin: DepartureOrigin
    ) -> None: ...


@runtime_checkable
class DecodedAccountFactory(Protocol):
    """Optional adapter-owned decoded-state consumption without changing legacy restore."""

    def restore_decoded(
        self,
        saved: AccountSnapshot,
        held: object,
        *,
        opening: AccountOpening,
        clock: AccountClock,
    ) -> _EvaluationAccount: ...


@dataclass(frozen=True, slots=True)
class NativeAccounts:
    """Native-only construction references; population is the actual same owner."""

    population: PopulationState
    factory: AccountFactory
    first_clock: AccountClock
    source: BarSource
    cursor: WalkCursor
    point_for: Callable[[BarWindow, int], ActingPoint]
