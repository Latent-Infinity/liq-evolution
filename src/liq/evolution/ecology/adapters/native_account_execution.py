"""Native per-bar order admission, execution and projection."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from typing import Any, assert_never, override

from liq.core import OrderRequest, OrderSide, OrderType, TimeInForce
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import Bar, Fill, UtcTimestamp
from liq.sim.continuation import ContinuationContext, NativeOpenMark
from liq.sim.fx import convert_to_usd

from . import native_account_state as st
from .native_account_bindings import NativeAccountAdvance
from .native_account_codec import parent_identity
from .native_account_orders import _NativeOrders
from .native_account_projection import AccountPublication, projected
from .native_account_state import ActingPoint as ActingPoint
from .native_account_state import FirstHalf as FirstHalf
from .native_account_state import RemainingHalf as RemainingHalf
from .native_account_validation import rates_identity


def closing_steps_bound(presentation: Any, context: ContinuationContext) -> int | None:
    """Most steps a departing account can need, or ``None`` when no count is structural.

    The venue's bound assumes a flat order fills whole; under a participation rule it fills
    over as many bars as its size needs, so only the run's own length bounds it.
    """
    if context.participation is not None:
        return None
    return presentation.structural_closing_steps


class _NativeExecution(_NativeOrders):
    """Advance the authoritative session and publish its actual account observation."""

    @override
    def _account_for_the_bar(self, bar: Bar, as_of: UtcTimestamp) -> None:
        """A native transition requires the explicit bound ActingPoint."""
        raise StateRefused("PROFILE")

    @override
    def _carry(self, from_price: float | None, to_price: float) -> None:
        """The native authority alone accounts for price movement."""
        raise StateRefused("PROFILE")

    @override
    def _act_on_what_was_decided_a_bar_ago(self, bar: Bar, as_of: UtcTimestamp) -> None:
        """Stateless default execution cannot service this native profile."""
        raise StateRefused("PROFILE")

    def advance(self, point: ActingPoint) -> NativeAccountAdvance:
        self._ready()
        match self._lifecycle:
            case st.Closed():
                raise StateRefused("STATE")
            case st.Active():
                pass
            case st.Closing(origin):
                limit = closing_steps_bound(
                    self.bindings.cost_presentation, self.bindings.context
                )
                if (
                    limit is not None
                    and point.decision_index - origin.decision_index > limit
                ):
                    raise StateRefused("STATE")
            case unreachable:
                assert_never(unreachable)
        if point.source_binding != self.bindings.context.source_hash or dict(
            point.fx_rates
        ) != dict(self.bindings.fx_rates):
            raise StateRefused("PROVENANCE")
        mark = NativeOpenMark(
            point.bar.instrument,
            point.bar.period_start,
            Decimal(str(point.bar.open)),
            dict(point.fx_rates),
        )
        view = self._session.current_view(mark)
        if point.native_bar_index != view.cursor.next_bar_index:
            raise StateRefused("CLOCK")
        requested = point.admission
        command = self._resolve_admission(requested)
        self._preflight_admission(command)
        previous_valuation = self._valuation
        self._poisoned = True
        if self._live_parent is None and self._queued is not None:
            queued = self._queued
            position = view.portfolio_state.positions.get(self.instrument)
            held = Decimal(0) if position is None else position.quantity
            delta = (
                Decimal(str(queued.target.target_exposure))
                * view.portfolio_state.equity
                / view.account_currency_unit_mark
                - held
            )
            if delta:
                ordinal = len(self._links)
                identity = parent_identity(
                    self.bindings.context, queued.origin, ordinal
                )
                order = OrderRequest(
                    client_order_id=identity,
                    symbol=self.instrument,
                    side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=abs(delta),
                    reference_price=mark.open,
                    timestamp=queued.target.as_of,
                    time_in_force=TimeInForce.GTC,
                )
                sliced = isinstance(command, FirstHalf)
                self._session.submit(
                    order,
                    origin_bar_index=queued.origin.native_origin_index,
                    sliced=sliced,
                )
                self._live_parent = st.ExecutionLink(
                    ordinal,
                    queued,
                    identity,
                    queued.origin.native_origin_index,
                    abs(delta),
                    Decimal(0),
                    abs(delta),
                    () if sliced else (identity,),
                    (),
                    self._fill_offset,
                    self._fill_offset,
                    self._rejection_offset,
                    self._rejection_offset,
                    len(self.fills),
                    len(self.fills),
                    "outstanding",
                    None,
                )
                self._links.append(self._live_parent)
            self._queued, self.pending = None, None
        if (
            isinstance(requested, FirstHalf)
            and requested.when_eligible
            and self._live_parent is None
        ):
            command = st.WholeParent()  # zero delta created no parent to slice
        self._admit(command)
        result = self._session.advance(
            self.bindings.cost_presentation._provider_bar(point.bar),
            absolute_bar_index=point.native_bar_index,
            next_bar_timestamp=point.next_period_start,
            source_exhausted=point.source_exhausted,
            fx_rates=dict(point.fx_rates),
            swap_rates=None,
        )
        observation = projected(
            result.portfolio_state,
            AccountPublication(
                self.agent.agent_id, self.instrument, point.bar.period_end
            ),
            result.cumulative_commissions,
        )
        self.equity, self.held, self.charged = (
            observation.equity,
            observation.exposures[self.instrument],
            observation.costs_charged,
        )
        self.states.append(observation)
        if self._live_parent is not None:
            link = self._live_parent
            if any(
                event.parent_order_id != link.native_parent_id
                for event in result.execution_events
            ):
                raise StateRefused("STATE")
            for fill in result.fills:
                self.fills.append(
                    Fill(
                        self.agent.agent_id,
                        self.instrument,
                        point.bar.period_end,
                        link.origin_target.target.target_exposure,
                        self.held,
                        float(fill.price),
                        float(fill.commission),
                        self.simulator.cost_scenario_id,
                    )
                )
            executed = link.executed_quantity + sum(
                (fill.quantity for fill in result.fills), Decimal(0)
            )
            retired = result.retired_orders
            link = replace(
                link,
                executed_quantity=executed,
                remaining_quantity=link.original_quantity - executed,
                fill_ids=link.fill_ids + tuple(fill.fill_id for fill in result.fills),
                native_fill_end=self._fill_offset + len(result.fills),
                native_rejection_end=self._rejection_offset
                + len(result.rejected_orders),
                ecology_outcome_end=len(self.fills),
                disposition="filled" if retired else "outstanding",
                retirement_reason=retired[0].reason if retired else None,
            )
            self._links[-1] = link
            self._live_parent = None if retired else link
            if (
                isinstance(self._admission, st.TwoChildProbe)
                and self._admission.parent_counter == link.parent_counter
                and result.fills
            ):
                phase = self._admission.phase
                if link.remaining_quantity == 0 and link.disposition == "filled":
                    phase = "complete"
                elif any(
                    event.child_order_id == link.child_ids[0]
                    and not event.fill.is_partial
                    for event in result.execution_events
                ):
                    phase = "first-filled"
                self._admission = st.TwoChildProbe(link.parent_counter, phase)
        self._fill_offset += len(result.fills)
        self._rejection_offset += len(result.rejected_orders)
        self._retired_offset += len(result.retired_orders)
        raw_close = Decimal(str(point.bar.close))
        self._valuation = st.MarkedClose(
            point.native_bar_index,
            point.decision_index,
            point.bar.period_start,
            point.bar.period_end,
            raw_close,
            convert_to_usd(raw_close, self.instrument, dict(point.fx_rates)),
            rates_identity(point.fx_rates),
        )
        completed = (
            isinstance(self._lifecycle, st.Closing)
            and not any(
                p.quantity != 0 for p in result.portfolio_state.positions.values()
            )
            and result.outstanding_parent_count == 0
            and result.settlement_entry_count == 0
            and self._queued is None
        )
        if completed:
            self._lifecycle = st.Closed(point.decision_index, point.bar.period_end)
        self._poisoned = False
        return NativeAccountAdvance(
            observation,
            result,
            () if not self._links else (self._links[-1],),
            completed,
            view,
            previous_valuation,
        )
