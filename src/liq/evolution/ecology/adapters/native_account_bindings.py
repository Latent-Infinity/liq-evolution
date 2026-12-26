"""Typed actual native-account construction inputs and advance outputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Protocol, assert_never
from uuid import NAMESPACE_URL, UUID, uuid5

from liq.evolution.ecology.account_factory import AccountClock as AccountClock
from liq.evolution.ecology.account_factory import AccountOpening as AccountOpening
from liq.evolution.ecology.account_origin import ShownOrigin
from liq.evolution.ecology.account_origin import rates_identity as rates_identity
from liq.evolution.ecology.checkpoint_state import (
    AccountSnapshot,
    NativeProfile,
    StateRefused,
)
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID
from liq.sim.continuation import ContinuationContext, OutstandingOrder

from . import native_account_state as st
from .liq_sim import LiqSimExecutionAdapter
from .native_account_state import NativeAccountAdvance as NativeAccountAdvance
from .native_account_state import TargetOrigin, origin_identity


@dataclass(frozen=True, slots=True)
class NativeAccountBindings:
    schema_version: int
    profile: NativeProfile
    run_id: str
    owner_id: str
    instrument: str
    context: ContinuationContext
    opening: AccountOpening
    cost_presentation: LiqSimExecutionAdapter
    opening_clock: AccountClock
    fx_rates: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        validate_clock_context(self.owner_id, self.opening_clock, self.context)
        object.__setattr__(self, "fx_rates", MappingProxyType(dict(self.fx_rates)))
        self.context.validate_rates(fx_rates=dict(self.fx_rates), swap_rates=None)

    @property
    def initial_native_index(self) -> int:
        return self.opening_clock.initial_native_index

    @property
    def first_period_start(self) -> datetime | None:
        return self.opening_clock.first_period_start

    @property
    def opened_as_of(self) -> datetime | None:
        return self.opening_clock.opened_as_of

    @property
    def mapping_identity(self) -> str:
        return self.opening_clock.mapping_identity


class NativeRestoreBindings(Protocol):
    @property
    def opening_clock(self) -> AccountClock: ...

    @property
    def opening(self) -> AccountOpening: ...

    @property
    def context(self) -> ContinuationContext: ...

    @property
    def cost_presentation(self) -> LiqSimExecutionAdapter: ...

    @property
    def fx_rates(self) -> Mapping[str, Decimal]: ...


def parent_identity(
    context: ContinuationContext, origin: TargetOrigin, ordinal: int
) -> UUID:
    """Keep original parent IDs caller-owned under the frozen canonical name."""
    kind, pairs = origin_identity(origin)
    name = [
        "ecology-native-parent-v1",
        context.run_id,
        context.owner_id,
        origin.decision_index,
        kind,
        pairs,
        ordinal,
    ]
    return uuid5(
        NAMESPACE_URL, json.dumps(name, ensure_ascii=True, separators=(",", ":"))
    )


def validate_probe_binding(
    probe: st.ProductionWhole | st.TwoChildProbe,
    links: tuple[st.ExecutionLink, ...],
    parents: Mapping[UUID, OutstandingOrder],
) -> None:
    """Bind the one captured probe to its original actual native child history."""
    match probe:
        case st.ProductionWhole():
            if any(parent.sliced for parent in parents.values()):
                raise StateRefused("PROVENANCE")
            return
        case st.TwoChildProbe():
            if (
                not st.counter(probe.parent_counter)
                or probe.parent_counter != 0
                or not links
            ):
                raise StateRefused("PROVENANCE")
            link = links[0]
            parent = parents.get(link.native_parent_id)
            if (
                parent is None
                or link.parent_counter != probe.parent_counter
                or not parent.sliced
                or not 1 <= len(parent.children) <= 2
                or any(
                    other.sliced
                    for identity, other in parents.items()
                    if identity != link.native_parent_id
                )
            ):
                raise StateRefused("PROVENANCE")
            first = parent.children[0]
            if first.request.quantity != parent.order.quantity / 2:
                raise StateRefused("PROVENANCE")
            if len(parent.children) == 2 and (
                first.executed_quantity != first.request.quantity
                or parent.children[1].request.quantity
                != parent.order.quantity - first.request.quantity
            ):
                raise StateRefused("PROVENANCE")
            expected = (
                "first-admitted"
                if first.executed_quantity != first.request.quantity
                else "first-filled"
            )
            if parent.remaining_quantity == 0:
                expected = "complete"
                if len(parent.children) != 2 or link.disposition != "filled":
                    raise StateRefused("PROVENANCE")
            if probe.phase != expected:
                raise StateRefused("PROVENANCE")
        case unreachable:
            assert_never(unreachable)


def validate_opening_clock(
    saved: AccountSnapshot,
    state: st.NativeEcologyAccountState,
    binding: NativeRestoreBindings,
) -> datetime:
    """Check the captured original clock without replaying or rebasing its native owner."""
    clock, native = state.opening_clock, state.native
    cursor, history = native.cursor, native.portfolio_states
    if clock != binding.opening_clock or clock.mapping_identity != dict(
        native.context.input_bindings
    ).get("ecology_native_mapping"):
        raise StateRefused("PROVENANCE")
    if cursor.next_bar_index != clock.initial_native_index + len(history):
        raise StateRefused("CLOCK")
    if history:
        if (
            clock.first_period_start is None
            or history[0].timestamp != clock.first_period_start
        ):
            raise StateRefused("CLOCK")
    elif (
        cursor.last_bar_timestamp is not None
        or cursor.next_bar_timestamp != clock.first_period_start
    ):
        raise StateRefused("CLOCK")
    if clock.opening_at_source_eof and (
        history
        or cursor.last_bar_timestamp is not None
        or cursor.next_bar_timestamp is not None
    ):
        raise StateRefused("CLOCK")
    if clock.opened_as_of is not None and (
        not saved.states or saved.states[0].as_of != clock.opened_as_of
    ):
        raise StateRefused("CLOCK")
    opening_stamp = clock.opened_as_of or clock.first_period_start
    if opening_stamp is None:
        raise StateRefused("CLOCK")
    return opening_stamp


def validate_clock_context(
    owner_id: str, clock: AccountClock, context: ContinuationContext
) -> None:
    """Refuse malformed original-clock metadata and roles before any native creation."""
    if type(clock) is not AccountClock:
        raise StateRefused("CLOCK")
    AccountClock.__post_init__(clock)
    if clock.mapping_identity != dict(context.input_bindings).get(
        "ecology_native_mapping"
    ):
        raise StateRefused("PROVENANCE")
    if owner_id == BOOK_ACCOUNT_ID:
        if (
            clock.opened_as_of is not None
            or clock.opening_decision_index is None
            or clock.opening_at_source_eof
        ):
            raise StateRefused("CLOCK")
    elif clock.opened_as_of is None and clock.opening_decision_index is not None:
        raise StateRefused("CLOCK")


def validate_owner_origin(owner_id: str, origin: TargetOrigin) -> None:
    """Keep captured book/member roles distinct, without rebasing historical revisions."""
    match origin:
        case st.BookOrigin(book_id=identity, member_revisions=members):
            ShownOrigin(
                origin.decision_index, origin.as_of, origin.matures_at_index, members
            )
            if (
                owner_id != BOOK_ACCOUNT_ID
                or identity != owner_id
                or any(identity == BOOK_ACCOUNT_ID for identity, _ in members)
            ):
                raise StateRefused("PROVENANCE")
        case (
            st.LearnedOrigin(agent_id=identity) | st.DepartureOrigin(agent_id=identity)
        ):
            if owner_id == BOOK_ACCOUNT_ID or identity != owner_id:
                raise StateRefused("PROVENANCE")
        case unreachable:
            assert_never(unreachable)


def validate_origin_graph(state: st.NativeEcologyAccountState) -> None:
    """Check every retained origin, including withdrawn targets and retired parents."""

    def offered(value: st.OriginTarget) -> None:
        st.OriginTarget.__post_init__(value)
        validate_owner_origin(state.owner_id, value.origin)
        if (value.target.agent_id, value.target.instrument) != (
            state.owner_id,
            state.instrument,
        ):
            raise StateRefused("OWNER")

    if state.queued_target is not None:
        offered(state.queued_target)
    for link in state.links:
        offered(link.origin_target)
    for disposition in state.queue_dispositions:
        offered(disposition.old)
        if disposition.replacement is not None:
            offered(disposition.replacement)
    match state.lifecycle:
        case st.Closing(origin=origin):
            validate_owner_origin(state.owner_id, origin)
        case st.Active() | st.Closed():
            pass
        case unreachable:
            assert_never(unreachable)
