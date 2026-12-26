"""The native account advances, queues, slices and departs against a real session.

Nothing here is market data: the rig prices declared constant bars, so every
figure is about the rig and none says anything about an instrument.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from liq.evolution.ecology.account_origin import FirstHalf, RemainingHalf
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import PositionTarget
from liq.sim.continuation import NativeStepDelta
from tests.ecology.native_rig import INSTRUMENT, Rig


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def _filled(rig: Rig, exposure: float = 0.5) -> None:
    rig.go(0)
    rig.queue(0, exposure)
    rig.go(1)


def test_a_queued_target_is_filled_whole_and_published() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    advanced = rig.go(1)
    (link,) = advanced.updated_links
    assert link.disposition == "filled"
    assert link.remaining_quantity == 0
    assert link.executed_quantity == link.original_quantity
    assert rig.account.held == advanced.observation.exposures[INSTRUMENT] > 0
    assert len(rig.account.fills) == 1
    assert rig.account.pending is None


def test_a_target_the_account_already_holds_submits_no_order() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.0)
    advanced = rig.go(1)
    assert advanced.updated_links == ()
    assert rig.account.fills == []
    assert rig.account.pending is None


def test_a_selling_target_reduces_the_holding() -> None:
    rig = Rig()
    _filled(rig)
    rig.queue(1, 0.0)
    advanced = rig.go(2)
    assert advanced.observation.exposures[INSTRUMENT] == pytest.approx(0.0)
    assert len(rig.account.fills) == 2


@pytest.mark.parametrize("case", ["source", "rates", "clock"])
def test_advance_refuses_a_point_not_bound_to_this_account(case: str) -> None:
    rig = Rig()
    match case:
        case "source":
            point, code = rig.point(0, source_binding="0" * 64), "PROVENANCE"
        case "rates":
            point, code = rig.point(0, fx_rates={"USD_JPY": Decimal(150)}), "PROVENANCE"
        case _:
            point, code = rig.point(0, native_bar_index=1), "CLOCK"
    with _refused(code):
        rig.account.advance(point)
    # Refused before any native effect: the account still takes its real first bar.
    assert rig.go(0).observation.equity == 1000.0


def test_native_roles_default_to_refusing_the_stateless_profile() -> None:
    rig = Rig()
    bar = rig.bar(0)
    with _refused("PROFILE"):
        rig.account._account_for_the_bar(bar, bar.period_end)
    with _refused("PROFILE"):
        rig.account._carry(None, 100.0)
    with _refused("PROFILE"):
        rig.account._act_on_what_was_decided_a_bar_ago(bar, bar.period_end)


def test_a_wrong_event_parent_poisons_the_account_for_good() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    original: Any = rig.account._session.advance

    def misbound(*args: object, **kwargs: object) -> NativeStepDelta:
        actual: NativeStepDelta = original(*args, **kwargs)
        changed = replace(actual.execution_events[0], parent_order_id=UUID(int=0))
        return replace(actual, execution_events=(changed, *actual.execution_events[1:]))

    rig.account._session.advance = misbound  # type: ignore[method-assign]
    with _refused("STATE"):
        rig.go(1)
    with _refused("STATE"):
        rig.account.advance(rig.point(2))
    with _refused("STATE"):
        rig.queue(1, 0.0)
    with _refused("STATE"):
        rig.account.snapshot()
    with _refused("STATE"):
        _ = rig.account.is_closing


def test_queueing_refuses_a_missing_origin_a_foreign_owner_and_instrument() -> None:
    rig = Rig()
    rig.go(0)
    with _refused("PROVENANCE"):
        rig.account.queue_target(rig.target(0, 0.5))
    foreign = PositionTarget("someone-else", INSTRUMENT, 0.5, rig.target(0, 0).as_of)
    with _refused("PROVENANCE"):
        rig.account.queue_target(foreign, origin=rig.origin(0))
    other_instrument = PositionTarget(rig.owner, "OTHER", 0.5, rig.target(0, 0).as_of)
    with _refused("OWNER"):
        rig.account.queue_target(other_instrument, origin=rig.origin(0))


def test_a_new_target_supersedes_and_a_none_withdraws_the_queued_one() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.queue(0, 0.25)
    rig.account.queue_target(None, origin=rig.origin(0))
    kinds = [d.kind for d in rig.account._queue_dispositions]
    assert kinds == ["superseded", "withdrawn"]
    assert rig.account.pending is None
    assert rig.account._queued is None


def test_a_two_child_plan_fills_in_halves_and_completes() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    first = rig.go(1, admission=FirstHalf())
    (half,) = first.updated_links
    assert half.executed_quantity == half.original_quantity / 2
    assert half.disposition == "outstanding"
    assert rig.account._admission == st.TwoChildProbe(0, "first-filled")
    second = rig.go(2, admission=RemainingHalf())
    (whole,) = second.updated_links
    assert whole.disposition == "filled"
    assert whole.executed_quantity == whole.original_quantity
    assert len(whole.child_ids) == 2
    assert rig.account._admission == st.TwoChildProbe(0, "complete")


def test_a_first_half_needs_an_untouched_account_with_a_queued_target() -> None:
    rig = Rig()
    rig.go(0)
    with _refused("PROVENANCE"):
        rig.account.advance(rig.point(1, admission=FirstHalf()))
    rig.queue(0, 0.5)
    rig.go(1)
    rig.queue(1, 0.0)
    with _refused("PROVENANCE"):
        rig.account.advance(rig.point(2, admission=FirstHalf()))


def test_a_first_half_of_a_target_already_held_has_no_parent_to_slice() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.0)
    with _refused("PROVENANCE"):
        rig.account.advance(rig.point(1, admission=FirstHalf()))


def test_a_remaining_half_without_a_first_half_is_refused() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    with _refused("PROVENANCE"):
        rig.account.advance(rig.point(1, admission=RemainingHalf()))


@pytest.mark.parametrize(
    "change",
    [
        "no live parent",
        "second child",
        "nothing executed",
        "nothing remaining",
        "quantities disagree",
    ],
)
def test_a_remaining_half_refuses_a_residual_that_is_not_the_original(
    change: str,
) -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1, admission=FirstHalf())
    link = rig.account._live_parent
    assert link is not None
    match change:
        case "no live parent":
            rig.account._live_parent = None
        case "second child":
            rig.account._live_parent = replace(
                link, child_ids=link.child_ids + link.child_ids
            )
        case "nothing executed":
            rig.account._live_parent = replace(link, executed_quantity=Decimal(0))
        case "nothing remaining":
            rig.account._live_parent = replace(link, remaining_quantity=Decimal(0))
        case _:
            rig.account._live_parent = replace(
                link, remaining_quantity=link.remaining_quantity + 1
            )
    with _refused("PROVENANCE"):
        rig.account.advance(rig.point(2, admission=RemainingHalf()))


def test_departure_cancels_the_residual_and_flattens_then_closes() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1, admission=FirstHalf())
    as_of = rig.account.states[-1].as_of
    assert rig.account.is_closing is False
    rig.account.close(as_of, origin=rig.origin(1, "departure"))
    assert rig.account.is_closing is True
    assert rig.account._links[-1].disposition == "cancelled"
    assert rig.account._links[-1].retirement_reason == "ecology_departure"
    assert rig.account._live_parent is None
    # A closing account takes no further targets, and cannot be closed twice.
    with _refused("STATE"):
        rig.queue(1, 0.5)
    with _refused("STATE"):
        rig.account.close(as_of, origin=rig.origin(1, "departure"))
    flat = rig.go(2)
    assert flat.lifecycle_complete is True
    assert rig.account._lifecycle == st.Closed(2, rig.bar(2).period_end)
    assert flat.observation.exposures[INSTRUMENT] == pytest.approx(0.0)
    # A closed account takes nothing further.
    with _refused("STATE"):
        rig.account.advance(rig.point(3))
    with _refused("STATE"):
        rig.queue(2, 0.5)
    with _refused("STATE"):
        rig.account.close(as_of, origin=rig.origin(1, "departure"))


def test_departure_supersedes_a_queued_target_with_a_flat_one() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    as_of = rig.account.states[-1].as_of
    rig.account.close(as_of, origin=rig.origin(0, "departure"))
    assert [d.kind for d in rig.account._queue_dispositions] == ["departure"]
    assert rig.account.pending is not None
    assert rig.account.pending.target_exposure == 0.0


def test_a_closing_account_with_a_residual_position_is_not_yet_complete() -> None:
    rig = Rig()
    _filled(rig)
    as_of = rig.account.states[-1].as_of
    rig.account.close(as_of, origin=rig.origin(1, "departure"))
    # The flat target is still queued, so the next bar has not yet completed it.
    assert rig.account._queued is not None
    assert rig.go(2).lifecycle_complete is True


@pytest.mark.parametrize(
    "case", ["no origin", "foreign owner", "other clock", "no states"]
)
def test_departure_refuses_origins_that_are_not_this_owners_latest_state(
    case: str,
) -> None:
    rig = Rig()
    if case != "no states":
        rig.go(0)
    as_of = rig.bar(0).period_end
    origin = rig.origin(0, "departure")
    match case:
        case "no origin":
            kwargs: dict[str, object] = {}
        case "foreign owner":
            kwargs = {"origin": replace(origin, agent_id="someone-else")}
        case "other clock":
            kwargs = {"origin": replace(origin, as_of=as_of.replace(minute=30))}
        case _:
            kwargs = {"origin": origin}
    with _refused("PROVENANCE"):
        cast("Any", rig.account).close(as_of, **kwargs)


class _Alien:
    """A value of no declared variant, standing in for corrupted local state."""


def test_exhaustiveness_guards_fire_on_a_lifecycle_of_no_declared_kind() -> None:
    rig = Rig()
    rig.go(0)
    cast("Any", rig.account)._lifecycle = _Alien()
    with pytest.raises(AssertionError):
        rig.queue(0, 0.5)
    with pytest.raises(AssertionError):
        rig.account.advance(rig.point(1))
    with pytest.raises(AssertionError):
        rig.account.close(
            rig.account.states[-1].as_of, origin=rig.origin(0, "departure")
        )


def test_exhaustiveness_guards_fire_on_an_admission_of_no_declared_kind() -> None:
    rig = Rig()
    rig.go(0)
    with pytest.raises(AssertionError):
        cast("Any", rig.account)._preflight_admission(_Alien())
    with pytest.raises(AssertionError):
        cast("Any", rig.account)._admit(SimpleNamespace(admission=_Alien()))
    cast("Any", rig.account)._admission = _Alien()
    with pytest.raises(AssertionError):
        rig.account._preflight_admission(RemainingHalf())


def _sliced_pair() -> tuple[Rig, Rig]:
    strict, eligible = Rig(), Rig()
    for rig, command in (
        (strict, FirstHalf()),
        (eligible, FirstHalf(when_eligible=True)),
    ):
        rig.go(0)
        rig.queue(0, 0.5)
        rig.go(1, admission=command)
    return strict, eligible


def test_an_eligible_first_half_of_a_zero_delta_target_is_a_no_op() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.0)
    advanced = rig.go(1, admission=FirstHalf(when_eligible=True))
    assert advanced.updated_links == ()
    assert rig.account._admission == st.ProductionWhole()
    assert rig.account._live_parent is None
    strict = Rig()
    strict.go(0)
    strict.queue(0, 0.0)
    with _refused("PROVENANCE"):
        strict.account.advance(strict.point(1, admission=FirstHalf()))


def test_an_eligible_first_half_of_a_nonzero_delta_slices_like_the_strict_form() -> (
    None
):
    strict, eligible = _sliced_pair()
    assert eligible.account._admission == st.TwoChildProbe(0, "first-filled")
    assert eligible.account._links == strict.account._links
    assert eligible.account._admission == strict.account._admission


def test_an_eligible_first_half_after_a_link_exists_is_the_whole_parent() -> None:
    rig = Rig()
    _filled(rig)
    rig.queue(1, 0.0)
    advanced = rig.go(2, admission=FirstHalf(when_eligible=True))
    (link,) = advanced.updated_links
    assert link.parent_counter == 1
    assert len(link.child_ids) == 1
    assert rig.account._admission == st.ProductionWhole()


def test_an_eligible_remaining_half_is_a_no_op_unless_first_filled() -> None:
    rig = Rig()
    _filled(rig)
    advanced = rig.go(2, admission=RemainingHalf(when_eligible=True))
    assert advanced.updated_links[0].child_ids == (
        advanced.updated_links[0].native_parent_id,
    )
    assert (
        len(rig.account._links) == 1 and rig.account._admission == st.ProductionWhole()
    )

    strict, eligible = _sliced_pair()
    strict.go(2, admission=RemainingHalf())
    eligible.go(2, admission=RemainingHalf(when_eligible=True))
    assert eligible.account._admission == st.TwoChildProbe(0, "complete")
    assert eligible.account._links == strict.account._links

    before = eligible.account._links
    eligible.go(3, admission=RemainingHalf(when_eligible=True))
    assert eligible.account._links == before
    assert eligible.account._admission == st.TwoChildProbe(0, "complete")


def test_a_shared_point_slices_only_the_account_that_is_eligible() -> None:
    eligible, other = Rig(), Rig()
    for rig, exposure in ((eligible, 0.5), (other, 0.0)):
        rig.go(0)
        rig.queue(0, exposure)
    command = FirstHalf(when_eligible=True)
    eligible.go(1, admission=command)
    other.go(1, admission=command)
    assert eligible.account._admission == st.TwoChildProbe(0, "first-filled")
    assert other.account._admission == st.ProductionWhole()
    assert other.account._links == []


def test_a_closing_account_that_outlives_its_structural_bound_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = Rig()
    _filled(rig)
    as_of = rig.account.states[-1].as_of
    rig.account.close(as_of, origin=rig.origin(1, "departure"))
    assert rig.bindings.cost_presentation.structural_closing_steps == 1
    assert rig.go(2).lifecycle_complete is True
    # One step is within the bound and completes; a bound of zero would refuse that same step.
    stalled = Rig()
    _filled(stalled)
    stalled.account.close(
        stalled.account.states[-1].as_of, origin=stalled.origin(1, "departure")
    )
    monkeypatch.setattr(
        type(stalled.bindings.cost_presentation),
        "structural_closing_steps",
        property(lambda _self: 0),
    )
    with _refused("STATE"):
        stalled.go(2)


def test_the_closing_bound_is_structural_only_without_settlement_or_shorts() -> None:
    from liq.evolution.ecology.adapters.liq_sim import (
        DEFAULT_MINIMUM_DELAY_BARS,
        LiqSimExecutionAdapter,
    )
    from tests.ecology.test_liq_sim_adapter import SCENARIOS, WITH_HEDGE, adapter

    presentation = adapter()
    assert presentation.structural_closing_steps == max(1, DEFAULT_MINIMUM_DELAY_BARS)
    delayed = LiqSimExecutionAdapter(
        cost_scenario_id=WITH_HEDGE, scenarios=SCENARIOS, minimum_delay_bars=3
    )
    assert delayed.structural_closing_steps == 3
    for field_name, value in (("settlement_days", 2), ("short_enabled", True)):
        hostile = adapter()
        setattr(hostile._provider, field_name, value)
        assert hostile.structural_closing_steps is None
