"""Detached native account provenance and local continuation values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import GetCoreSchemaHandler, GetPydanticSchema
from pydantic_core import core_schema

from liq.evolution.ecology.account_factory import AccountClock
from liq.evolution.ecology.account_origin import ActingPoint as ActingPoint
from liq.evolution.ecology.account_origin import BookOrigin as BookOrigin
from liq.evolution.ecology.account_origin import DepartureOrigin as DepartureOrigin
from liq.evolution.ecology.account_origin import FirstHalf as FirstHalf
from liq.evolution.ecology.account_origin import LearnedOrigin as LearnedOrigin
from liq.evolution.ecology.account_origin import OriginTarget as OriginTarget
from liq.evolution.ecology.account_origin import RemainingHalf as RemainingHalf
from liq.evolution.ecology.account_origin import TargetOrigin as TargetOrigin
from liq.evolution.ecology.account_origin import WholeParent as WholeParent
from liq.evolution.ecology.account_origin import _OriginClock as _OriginClock
from liq.evolution.ecology.account_origin import counter as counter
from liq.evolution.ecology.account_origin import origin_identity as origin_identity
from liq.evolution.ecology.checkpoint_state import (
    NATIVE_PROFILE,
    PARTICIPATION_PROFILE,
    NativeProfile,
    StateRefused,
)
from liq.evolution.ecology.types import AccountState
from liq.sim.continuation import (
    ContinuationContext,
    NativeAccountView,
    NativeStepDelta,
    SimulatorContinuation,
)


def profile_of(context: ContinuationContext) -> NativeProfile:
    """The one profile a context's participation declaration admits."""
    return NATIVE_PROFILE if context.participation is None else PARTICIPATION_PROFILE


def _finite_decimal(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise StateRefused("STATE")
    return value


def _decimal_text(value: Decimal) -> str:
    return str(_finite_decimal(value))


def _decimal_schema(
    _source: type[Decimal], _handler: GetCoreSchemaHandler
) -> core_schema.CoreSchema:
    text = core_schema.no_info_after_validator_function(
        Decimal, core_schema.str_schema(strict=True)
    )
    return core_schema.json_or_python_schema(
        json_schema=core_schema.no_info_after_validator_function(_finite_decimal, text),
        python_schema=core_schema.no_info_after_validator_function(
            _finite_decimal, core_schema.is_instance_schema(Decimal)
        ),
        serialization=core_schema.plain_serializer_function_ser_schema(
            _decimal_text, return_schema=core_schema.str_schema()
        ),
    )


type ExactDecimal = Annotated[Decimal, GetPydanticSchema(_decimal_schema)]


@dataclass(frozen=True, slots=True)
class UnmarkedFlat:
    as_of: datetime | None


@dataclass(frozen=True, slots=True)
class MarkedClose:
    native_index: int
    decision_index: int
    period_start: datetime
    period_end: datetime
    raw_close: ExactDecimal
    account_unit_mark: ExactDecimal
    fx_identity: str


@dataclass(frozen=True, slots=True)
class Active:
    """The owner still receives decisions."""


@dataclass(frozen=True, slots=True)
class Closing:
    origin: DepartureOrigin


@dataclass(frozen=True, slots=True)
class Closed:
    decision_index: int
    as_of: datetime


@dataclass(frozen=True, slots=True)
class QueueDisposition:
    old: OriginTarget
    replacement: OriginTarget | None
    decision_index: int
    as_of: datetime
    kind: Literal["superseded", "withdrawn", "departure"]


@dataclass(frozen=True, slots=True)
class ProductionWhole:
    """There is no engineering child plan."""


@dataclass(frozen=True, slots=True)
class TwoChildProbe:
    parent_counter: int
    phase: Literal["first-admitted", "first-filled", "complete"]


@dataclass(frozen=True, slots=True)
class ExecutionLink:
    parent_counter: int
    origin_target: OriginTarget
    native_parent_id: UUID
    original_native_origin_index: int
    original_quantity: ExactDecimal
    executed_quantity: ExactDecimal
    remaining_quantity: ExactDecimal
    child_ids: tuple[UUID, ...]
    fill_ids: tuple[UUID, ...]
    native_fill_begin: int
    native_fill_end: int
    native_rejection_begin: int
    native_rejection_end: int
    ecology_outcome_begin: int
    ecology_outcome_end: int
    disposition: Literal["outstanding", "filled", "cancelled"]
    retirement_reason: str | None


@dataclass(frozen=True, slots=True)
class NativeAccountMetadata:
    schema_version: int
    profile: NativeProfile
    run_id: str
    owner_id: str
    instrument: str
    opening_clock: AccountClock
    valuation: UnmarkedFlat | MarkedClose
    observation: AccountState | None
    queued_target: OriginTarget | None
    links: tuple[ExecutionLink, ...]
    live_parent_id: UUID | None
    next_parent_counter: int
    next_native_fill_offset: int
    next_native_rejection_offset: int
    next_native_retired_offset: int
    next_ecology_outcome_offset: int
    next_ecology_state_offset: int
    queue_dispositions: tuple[QueueDisposition, ...]
    lifecycle: Active | Closing | Closed
    admission_state: ProductionWhole | TwoChildProbe
    poisoned: bool


@dataclass(frozen=True, slots=True)
class NativeEcologyAccountState(NativeAccountMetadata):
    native: SimulatorContinuation


@dataclass(frozen=True, slots=True)
class NativeAccountAdvance:
    observation: AccountState
    native_delta: NativeStepDelta
    updated_links: tuple[ExecutionLink, ...]
    lifecycle_complete: bool
    opening_view: NativeAccountView
    previous_valuation: UnmarkedFlat | MarkedClose
