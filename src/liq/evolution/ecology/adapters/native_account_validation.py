"""Native fragment identity graph and account correspondence validation."""

from __future__ import annotations

from decimal import Decimal
from typing import assert_never

from liq.evolution.ecology.account_checkpoint import validate_account_history
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.step import DecisionStep
from liq.sim.fx import convert_to_usd

from . import native_account_bindings as checks
from .native_account_bindings import NativeRestoreBindings as NativeRestoreBindings
from .native_account_bindings import parent_identity as parent_identity
from .native_account_bindings import rates_identity as rates_identity
from .native_account_bindings import validate_opening_clock, validate_probe_binding
from .native_account_projection import AccountPublication, projected
from .native_account_state import (
    Closed,
    MarkedClose,
    NativeEcologyAccountState,
    UnmarkedFlat,
    counter,
    profile_of,
)


def _check_graph(state: NativeEcologyAccountState) -> None:
    native = state.native
    checks.validate_clock_context(state.owner_id, state.opening_clock, native.context)
    checks.validate_origin_graph(state)
    counters = (
        state.next_parent_counter,
        state.next_native_fill_offset,
        state.next_native_rejection_offset,
        state.next_native_retired_offset,
        state.next_ecology_outcome_offset,
        state.next_ecology_state_offset,
    )
    if (
        type(state.schema_version) is not int
        or state.schema_version != 2
        or state.profile != profile_of(native.context)
        or state.poisoned is not False
        or not all(counter(value) for value in counters)
        or (state.run_id, state.owner_id, state.instrument)
        != (native.context.run_id, native.context.owner_id, native.context.instrument)
        or state.next_native_fill_offset != len(native.fills)
        or state.next_native_rejection_offset != len(native.rejected_orders)
        or state.next_native_retired_offset != len(native.retired_orders)
    ):
        raise StateRefused("STATE")
    parents = {p.order.client_order_id: p for p in native.outstanding}
    parents.update(
        (r.order.order.client_order_id, r.order) for r in native.retired_orders
    )
    validate_probe_binding(state.admission_state, state.links, parents)
    retirements = {r.order.order.client_order_id: r for r in native.retired_orders}
    if len(parents) != len(state.links) or state.next_parent_counter != len(
        state.links
    ):
        raise StateRefused("STATE")
    live_ids = tuple(order.order.client_order_id for order in native.outstanding)
    if live_ids != (() if state.live_parent_id is None else (state.live_parent_id,)):
        raise StateRefused("STATE")
    for index, link in enumerate(state.links):
        parent = parents.get(link.native_parent_id)
        retired = retirements.get(link.native_parent_id)
        if (
            parent is None
            or (
                link.origin_target.target.agent_id,
                link.origin_target.target.instrument,
            )
            != (state.owner_id, state.instrument)
            or (link.disposition, link.retirement_reason)
            != (
                ("outstanding", None)
                if retired is None
                else (retired.disposition, retired.reason)
            )
            or (
                retired is not None
                and retired.disposition not in ("filled", "cancelled")
            )
            or link.parent_counter != index
            or link.native_parent_id
            != parent_identity(native.context, link.origin_target.origin, index)
            or (
                link.original_quantity,
                link.executed_quantity,
                link.remaining_quantity,
                link.original_native_origin_index,
            )
            != (
                parent.order.quantity,
                parent.executed_quantity,
                parent.remaining_quantity,
                parent.origin_bar_index,
            )
            or link.original_native_origin_index
            != link.origin_target.origin.native_origin_index
            or link.fill_ids != parent.seen_fill_ids
            or link.child_ids
            != (
                tuple(c.request.client_order_id for c in parent.children)
                if parent.sliced
                else (parent.order.client_order_id,)
            )
            or not 0
            <= link.native_fill_begin
            <= link.native_fill_end
            <= len(native.fills)
            or tuple(
                f.fill_id
                for f in native.fills[link.native_fill_begin : link.native_fill_end]
            )
            != link.fill_ids
        ):
            raise StateRefused("STATE")


def validate_native_account(
    saved: AccountSnapshot,
    state: NativeEcologyAccountState,
    binding: NativeRestoreBindings,
) -> None:
    """Validate a detached complete account before installing its actual native owner."""
    _check_graph(state)
    opening_stamp = validate_opening_clock(saved, state, binding)
    if (
        saved.accounting_profile != state.profile
        or type(saved.profile_schema_version) is not int
        or saved.profile_schema_version != 1
        or state.native.context != binding.context
        or (saved.agent_id, saved.instrument) != (state.owner_id, state.instrument)
        or state.next_ecology_outcome_offset != len(saved.fills)
        or state.next_ecology_state_offset != len(saved.states)
        or dict(binding.context.input_bindings).get("ecology_native_mapping")
        != binding.opening_clock.mapping_identity
    ):
        raise StateRefused("PROVENANCE")
    binding.context.validate_rates(fx_rates=dict(binding.fx_rates), swap_rates=None)
    DecisionStep.restored(saved.cursor)
    validate_account_history(saved, binding.cost_presentation)
    queued = state.queued_target
    if saved.pending != (None if queued is None else queued.target) or (
        queued is not None
        and (queued.target.agent_id, queued.target.instrument)
        != (state.owner_id, state.instrument)
    ):
        raise StateRefused("OWNER")
    for link in state.links:
        if (
            not 0
            <= link.ecology_outcome_begin
            <= link.ecology_outcome_end
            <= len(saved.fills)
        ):
            raise StateRefused("STATE")
        if any(
            outcome.requested_exposure != link.origin_target.target.target_exposure
            for outcome in saved.fills[
                link.ecology_outcome_begin : link.ecology_outcome_end
            ]
        ):
            raise StateRefused("STATE")
    if isinstance(state.lifecycle, Closed) and (
        state.queued_target is not None
        or state.native.outstanding
        or state.native.native_checkpoint.account_state.settlement_queue
        or any(
            p.net_quantity != 0
            for p in state.native.native_checkpoint.account_state.positions.values()
        )
        or not isinstance(state.valuation, MarkedClose)
        or (state.lifecycle.decision_index, state.lifecycle.as_of)
        != (state.valuation.decision_index, state.valuation.period_end)
    ):
        raise StateRefused("STATE")
    match state.valuation:
        case UnmarkedFlat(as_of=opened):
            native = state.native
            account = native.native_checkpoint.account_state
            if (
                opened != binding.opening_clock.opened_as_of
                or native.cursor.last_bar_timestamp is not None
                or native.cursor.next_bar_index
                != binding.opening_clock.initial_native_index
                or native.cursor.next_bar_timestamp
                != binding.opening_clock.first_period_start
                or native.cursor.source_exhausted
                or native.fills
                or native.outstanding
                or native.portfolio_states
                or native.rejected_orders
                or native.retired_orders
                or account.positions
                or account.unsettled_cash
                or account.settlement_queue
                or account.cash
                != native.native_checkpoint.simulator_config.initial_capital
                or account.cash != Decimal(str(binding.opening.opening_equity))
            ):
                raise StateRefused("STATE")
            expected = projected(
                account.to_portfolio_state({}, opening_stamp, dict(binding.fx_rates)),
                AccountPublication(
                    state.owner_id,
                    state.instrument,
                    opening_stamp,
                ),
                Decimal(0),
            )
            if (
                state.observation != (None if opened is None else expected)
                or saved.states != (() if opened is None else (expected,))
                or (saved.equity, saved.held, saved.charged)
                != (expected.equity, 0.0, 0.0)
            ):
                raise StateRefused("STATE")
        case MarkedClose() as mark:
            native = state.native
            unit = convert_to_usd(
                mark.raw_close, state.instrument, dict(binding.fx_rates)
            )
            actual = native.native_checkpoint.account_state.to_portfolio_state(
                {state.instrument: mark.raw_close},
                mark.period_start,
                dict(binding.fx_rates),
            )
            commissions = sum((fill.commission for fill in native.fills), Decimal(0))
            expected = projected(
                actual,
                AccountPublication(state.owner_id, state.instrument, mark.period_end),
                commissions,
            )
            if (
                mark.account_unit_mark != unit
                or mark.fx_identity != rates_identity(binding.fx_rates)
                or not native.portfolio_states
                or actual != native.portfolio_states[-1]
                or mark.native_index != native.cursor.next_bar_index - 1
                or mark.period_start != native.cursor.last_bar_timestamp
                or state.observation != expected
                or not saved.states
                or saved.states[-1] != expected
                or (saved.equity, saved.held, saved.charged)
                != (
                    expected.equity,
                    expected.exposures[state.instrument],
                    expected.costs_charged,
                )
            ):
                raise StateRefused("STATE")
        case unreachable:
            assert_never(unreachable)
