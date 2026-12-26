"""Actual native OPEN/delta evidence for the aggregate book."""

from collections.abc import Mapping
from decimal import Decimal
from typing import assert_never

from liq.core import Fill as NativeFill
from liq.core import OrderSide, PortfolioState
from liq.evolution.ecology.account_factory import BookExecutionFill, NativeBookExecution
from liq.evolution.ecology.account_origin import (
    ActingPoint,
    BookOrigin,
    DepartureOrigin,
    LearnedOrigin,
)
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID
from liq.sim.fx import convert_to_usd

from .native_account_bindings import (
    NativeAccountAdvance,
    rates_identity,
    validate_owner_origin,
)
from .native_account_projection import AccountPublication, projected
from .native_account_state import MarkedClose, UnmarkedFlat


def _quantity(state: PortfolioState, instrument: str) -> Decimal:
    position = state.positions.get(instrument)
    return Decimal(0) if position is None else position.quantity


def _same_execution(left: NativeFill, right: NativeFill) -> bool:
    """Match the execution; native accounting derives realized_pnl after its callback."""
    return (
        left.fill_id,
        left.client_order_id,
        left.symbol,
        left.side,
        left.quantity,
        left.price,
        left.commission,
        left.slippage,
        left.exchange_order_id,
        left.provider,
        left.is_partial,
        left.timestamp,
    ) == (
        right.fill_id,
        right.client_order_id,
        right.symbol,
        right.side,
        right.quantity,
        right.price,
        right.commission,
        right.slippage,
        right.exchange_order_id,
        right.provider,
        right.is_partial,
        right.timestamp,
    )


def book_execution(
    point: ActingPoint,
    result: NativeAccountAdvance,
    *,
    source_hash: str,
    mapping_identity: str,
    fx_rates: Mapping[str, Decimal],
) -> NativeBookExecution:
    view, delta = result.opening_view, result.native_delta
    if (
        dict(point.fx_rates) != dict(fx_rates)
        or point.source_binding != source_hash
        or view.cursor.next_bar_index != point.native_bar_index
        or delta.cursor.next_bar_index != point.native_bar_index + 1
        or delta.cursor.last_bar_timestamp != point.bar.period_start
        or delta.portfolio_state.timestamp != point.bar.period_start
        or result.observation.as_of != point.bar.period_end
        or result.observation.equity != float(delta.portfolio_state.equity)
        or delta.funding_charged != 0
    ):
        raise StateRefused("PROVENANCE")
    expected = projected(
        delta.portfolio_state,
        AccountPublication(BOOK_ACCOUNT_ID, point.bar.instrument, point.bar.period_end),
        delta.cumulative_commissions,
    )
    if result.observation != expected:
        raise StateRefused("PROVENANCE")
    prior_index, prior_end, prior_close = None, None, None
    match result.previous_valuation:
        case MarkedClose() as previous:
            if (
                previous.native_index != view.cursor.next_bar_index - 1
                or previous.period_start != view.cursor.last_bar_timestamp
                or previous.period_end > point.bar.period_start
                or previous.fx_identity != rates_identity(fx_rates)
            ):
                raise StateRefused("CLOCK")
            prior_index, prior_end, prior_close = (
                previous.native_index,
                previous.period_end,
                previous.account_unit_mark,
            )
        case UnmarkedFlat():
            if (
                _quantity(view.portfolio_state, point.bar.instrument) != 0
                or view.cursor.last_bar_timestamp is not None
                or view.cumulative_commissions != 0
            ):
                raise StateRefused("STATE")
        case unreachable:
            assert_never(unreachable)
    if len(delta.execution_events) != len(delta.fills) or any(
        not _same_execution(event.fill, fill)
        for event, fill in zip(delta.execution_events, delta.fills, strict=True)
    ):
        raise StateRefused("STATE")
    link = None if not result.updated_links else result.updated_links[0]
    if delta.fills and (
        link is None
        or tuple(fill.fill_id for fill in delta.fills)
        != link.fill_ids[-len(delta.fills) :]
    ):
        raise StateRefused("STATE")
    fills: list[BookExecutionFill] = []
    for event in delta.execution_events:
        if (
            link is None
            or event.parent_order_id != link.native_parent_id
            or event.child_order_id not in link.child_ids
            or event.absolute_bar_index != point.native_bar_index
            or event.fill.client_order_id != event.child_order_id
            or event.fill.symbol != point.bar.instrument
            or event.fill.timestamp != point.bar.period_start
        ):
            raise StateRefused("STATE")
        origin = link.origin_target.origin
        match origin:
            case BookOrigin():
                validate_owner_origin(BOOK_ACCOUNT_ID, origin)
            case LearnedOrigin() | DepartureOrigin():
                raise StateRefused("PROVENANCE")
            case unreachable:
                assert_never(unreachable)
        actual = event.fill
        match actual.side:
            case OrderSide.BUY:
                signed = actual.quantity
            case OrderSide.SELL:
                signed = -actual.quantity
            case unreachable:
                assert_never(unreachable)
        fills.append(
            BookExecutionFill(
                event.parent_order_id,
                event.child_order_id,
                actual.fill_id,
                origin,
                signed,
                convert_to_usd(actual.price, point.bar.instrument, dict(fx_rates)),
                actual.commission,
            )
        )
    if (
        len({fill.fill_id for fill in fills}) != len(fills)
        or _quantity(delta.portfolio_state, point.bar.instrument)
        != _quantity(view.portfolio_state, point.bar.instrument)
        + sum((fill.signed_quantity for fill in fills), Decimal(0))
        or delta.cumulative_commissions
        != view.cumulative_commissions
        + sum((fill.commission for fill in fills), Decimal(0))
    ):
        raise StateRefused("STATE")
    return NativeBookExecution(
        BOOK_ACCOUNT_ID,
        point.bar.instrument,
        point.decision_index,
        point.native_bar_index,
        point.bar.period_start,
        point.bar.period_end,
        source_hash,
        mapping_identity,
        rates_identity(fx_rates),
        prior_index,
        prior_end,
        prior_close,
        view.account_currency_unit_mark,
        convert_to_usd(
            Decimal(str(point.bar.close)), point.bar.instrument, dict(fx_rates)
        ),
        _quantity(view.portfolio_state, point.bar.instrument),
        _quantity(delta.portfolio_state, point.bar.instrument),
        view.portfolio_state.equity,
        delta.portfolio_state.equity,
        view.cumulative_commissions,
        delta.cumulative_commissions,
        tuple(fills),
    )
