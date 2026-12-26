"""The aggregate book's native evidence is read off an actual advance, or refused.

Nothing here is market data: the rig prices declared constant bars. Each refusal
alters exactly one thing about an advance the native session genuinely produced.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from liq.evolution.ecology.account_factory import NativeBookExecution
from liq.evolution.ecology.account_origin import ActingPoint
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.adapters.native_account_evidence import book_execution
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID
from tests.ecology.native_rig import IDENTITY, INSTRUMENT, START, Rig

type Advance = st.NativeAccountAdvance


def _evidence(
    rig: Rig, point: ActingPoint, result: Advance, **changes: object
) -> NativeBookExecution:
    arguments: dict[str, object] = {
        "source_hash": IDENTITY,
        "mapping_identity": IDENTITY,
        "fx_rates": {},
    }
    return book_execution(point, result, **cast("Any", {**arguments, **changes}))


def _traded() -> tuple[Rig, ActingPoint, Advance]:
    """A book that bought on its second bar, advanced a third time while holding."""
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    rig.go(1)
    point = rig.point(2)
    return rig, point, rig.account.advance(point)


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def test_the_first_bar_has_no_previous_close_and_no_fills() -> None:
    rig = Rig(book=True)
    point = rig.point(0)
    evidence = _evidence(rig, point, rig.account.advance(point))
    assert evidence.owner_id == BOOK_ACCOUNT_ID
    assert evidence.previous_native_index is None
    assert evidence.previous_period_end is None
    assert evidence.previous_unit_close is None
    assert evidence.fills == ()
    assert evidence.prior_quantity == evidence.post_quantity == 0
    assert evidence.unit_close == Decimal("100.0")


def test_a_buy_is_read_with_its_book_origin_and_signed_quantity() -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    evidence = _evidence(rig, point, result)
    (fill,) = evidence.fills
    assert fill.signed_quantity > 0
    assert fill.parent_origin == rig.origin(0, "book")
    assert fill.parent_order_id == result.updated_links[0].native_parent_id
    assert evidence.post_quantity == fill.signed_quantity
    assert evidence.commissions_after == fill.commission
    assert evidence.previous_native_index == 0


def test_a_sell_is_read_as_a_negative_signed_quantity() -> None:
    rig, _, _ = _traded()
    rig.queue(2, 0.0, "book")
    point = rig.point(3)
    evidence = _evidence(rig, point, rig.account.advance(point))
    (fill,) = evidence.fills
    assert fill.signed_quantity < 0
    assert evidence.prior_quantity > 0
    assert evidence.post_quantity == 0


def test_a_held_bar_carries_the_previous_close_forward() -> None:
    _, point, result = _traded()
    evidence = _evidence(_, point, result)
    assert evidence.fills == ()
    assert evidence.previous_native_index == 1
    assert evidence.previous_unit_close == Decimal("100.0")
    assert evidence.prior_quantity == evidence.post_quantity > 0


def _swap_point(
    rig: Rig, point: ActingPoint, result: Advance
) -> tuple[ActingPoint, Advance]:
    return point, result


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p, r: (replace(p, source_binding="0" * 64), r),
        lambda p, r: (replace(p, native_bar_index=p.native_bar_index + 1), r),
        lambda p, r: (replace(p, fx_rates={"USD_JPY": Decimal(150)}), r),
        lambda p, r: (
            p,
            replace(
                r, native_delta=replace(r.native_delta, funding_charged=Decimal(1))
            ),
        ),
        lambda p, r: (
            p,
            replace(
                r,
                observation=replace(r.observation, as_of=p.bar.period_start),
            ),
        ),
        lambda p, r: (
            p,
            replace(r, observation=replace(r.observation, equity=1.0)),
        ),
        lambda p, r: (
            p,
            replace(r, observation=replace(r.observation, costs_charged=7.0)),
        ),
    ],
    ids=[
        "source",
        "native index",
        "rates",
        "funding",
        "observation clock",
        "observation equity",
        "observation costs",
    ],
)
def test_evidence_not_bound_to_the_point_and_observation_is_provenance(
    mutate: Callable[[ActingPoint, Advance], tuple[ActingPoint, Advance]],
) -> None:
    rig, point, result = _traded()
    changed_point, changed = mutate(point, result)
    with _refused("PROVENANCE"):
        _evidence(rig, changed_point, changed)


def test_a_delta_cursor_that_is_not_one_ahead_is_provenance() -> None:
    rig, point, result = _traded()
    cursor = replace(result.native_delta.cursor, next_bar_index=99)
    with _refused("PROVENANCE"):
        _evidence(
            rig,
            point,
            replace(result, native_delta=replace(result.native_delta, cursor=cursor)),
        )
    stale = replace(result.native_delta.cursor, last_bar_timestamp=START)
    with _refused("PROVENANCE"):
        _evidence(
            rig,
            point,
            replace(result, native_delta=replace(result.native_delta, cursor=stale)),
        )


def test_a_delta_portfolio_stamped_off_the_bar_is_provenance() -> None:
    rig, point, result = _traded()
    portfolio = result.native_delta.portfolio_state.model_copy(
        update={"timestamp": START}
    )
    with _refused("PROVENANCE"):
        _evidence(
            rig,
            point,
            replace(
                result,
                native_delta=replace(result.native_delta, portfolio_state=portfolio),
            ),
        )


def test_an_opening_view_off_the_point_clock_is_provenance() -> None:
    rig, point, result = _traded()
    cursor = replace(result.opening_view.cursor, next_bar_index=0)
    with _refused("PROVENANCE"):
        _evidence(
            rig,
            point,
            replace(result, opening_view=replace(result.opening_view, cursor=cursor)),
        )


def test_a_previous_close_off_the_native_clock_is_refused_as_clock() -> None:
    rig, point, result = _traded()
    previous = result.previous_valuation
    assert isinstance(previous, st.MarkedClose)
    for changed in (
        replace(previous, native_index=previous.native_index + 5),
        replace(previous, period_start=START),
        replace(previous, period_end=point.bar.period_end),
        replace(previous, fx_identity="0" * 64),
    ):
        with _refused("CLOCK"):
            _evidence(rig, point, replace(result, previous_valuation=changed))


def test_an_unmarked_opening_must_be_flat_unclocked_and_uncharged() -> None:
    # The opening view of the third bar holds a position, has a clock and was charged.
    rig, point, result = _traded()
    with _refused("STATE"):
        _evidence(rig, point, replace(result, previous_valuation=st.UnmarkedFlat(None)))


def test_events_and_fills_must_be_the_same_executions() -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    delta = result.native_delta
    fewer = replace(delta, fills=())
    with _refused("STATE"):
        _evidence(rig, point, replace(result, native_delta=fewer))
    other = delta.fills[0].model_copy(update={"quantity": delta.fills[0].quantity + 1})
    with _refused("STATE"):
        _evidence(
            rig, point, replace(result, native_delta=replace(delta, fills=(other,)))
        )


def test_fills_need_a_link_that_ends_with_exactly_their_ids() -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    with _refused("STATE"):
        _evidence(rig, point, replace(result, updated_links=()))
    (link,) = result.updated_links
    with _refused("STATE"):
        _evidence(
            rig,
            point,
            replace(result, updated_links=(replace(link, fill_ids=(UUID(int=1),)),)),
        )


@pytest.mark.parametrize(
    "change",
    ["parent", "child", "index", "client order", "symbol", "stamp"],
)
def test_an_event_that_is_not_this_links_child_at_this_bar_is_refused(
    change: str,
) -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    delta = result.native_delta
    (event,) = delta.execution_events
    match change:
        case "parent":
            event = replace(event, parent_order_id=UUID(int=0))
        case "child":
            event = replace(event, child_order_id=UUID(int=0))
        case "index":
            event = replace(event, absolute_bar_index=7)
        case "client order":
            event = replace(
                event,
                fill=event.fill.model_copy(update={"client_order_id": UUID(int=0)}),
            )
        case "symbol":
            event = replace(
                event, fill=event.fill.model_copy(update={"symbol": "OTHER"})
            )
        case _:
            event = replace(
                event, fill=event.fill.model_copy(update={"timestamp": START})
            )
    # The fill list moves with the event so only the event/link relation differs.
    fills = (
        (event.fill,) if change in ("client order", "symbol", "stamp") else delta.fills
    )
    changed = replace(delta, execution_events=(event,), fills=fills)
    with _refused("STATE"):
        _evidence(rig, point, replace(result, native_delta=changed))


def test_a_book_fill_may_not_carry_a_learned_origin() -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    (link,) = result.updated_links
    learned = replace(
        link.origin_target,
        origin=replace(rig.origin(0), agent_id=BOOK_ACCOUNT_ID),
    )
    with _refused("PROVENANCE"):
        _evidence(
            rig,
            point,
            replace(result, updated_links=(replace(link, origin_target=learned),)),
        )


def test_a_book_origin_naming_another_book_is_refused_as_provenance() -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    (link,) = result.updated_links
    foreign = replace(rig.origin(0, "book"), book_id="another-book")
    target = replace(link.origin_target.target, agent_id="another-book")
    changed = replace(link.origin_target, target=target, origin=foreign)
    with _refused("PROVENANCE"):
        _evidence(
            rig,
            point,
            replace(result, updated_links=(replace(link, origin_target=changed),)),
        )


@pytest.mark.parametrize("which", ["quantity", "commissions"])
def test_the_account_change_must_be_the_sum_of_the_fills(which: str) -> None:
    rig, point, result = _traded()
    view = result.opening_view
    if which == "quantity":
        position = next(iter(view.portfolio_state.positions.values()))
        position = position.model_copy(update={"quantity": position.quantity + 1})
        state = view.portfolio_state.model_copy(
            update={"positions": {INSTRUMENT: position}}
        )
        changed = replace(view, portfolio_state=state)
    else:
        changed = replace(view, cumulative_commissions=view.cumulative_commissions + 1)
    with _refused("STATE"):
        _evidence(rig, point, replace(result, opening_view=changed))


class _Alien:
    """A value of no declared variant, standing in for corrupted local state."""


def test_exhaustiveness_guards_fire_on_values_of_no_declared_kind() -> None:
    rig = Rig(book=True)
    rig.go(0)
    rig.queue(0, 0.5, "book")
    point = rig.point(1)
    result = rig.account.advance(point)
    with pytest.raises(AssertionError):
        _evidence(rig, point, replace(result, previous_valuation=_Alien()))  # type: ignore[arg-type]
    (link,) = result.updated_links
    alien_origin = SimpleNamespace(origin=_Alien())
    with pytest.raises(AssertionError):
        _evidence(
            rig,
            point,
            replace(result, updated_links=(replace(link, origin_target=alien_origin),)),
        )  # type: ignore[arg-type]
    (event,) = result.native_delta.execution_events
    sideless = event.fill.model_copy(update={"side": "hold"})
    delta = replace(
        result.native_delta,
        execution_events=(replace(event, fill=sideless),),
        fills=(sideless,),
    )
    with pytest.raises(AssertionError):
        _evidence(rig, point, replace(result, native_delta=delta))
