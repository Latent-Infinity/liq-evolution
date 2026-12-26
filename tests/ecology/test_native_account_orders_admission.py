"""Native target admission, departure and probe preflight on an opened, unpriced account.

Nothing here is market data: the account is opened once at a declared instant,
no bar is priced and no order is ever submitted.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from liq.evolution.ecology.account_origin import (
    BookOrigin,
    DepartureOrigin,
    FirstHalf,
    LearnedOrigin,
    RemainingHalf,
    WholeParent,
)
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.checkpoint_state import DecisionCursor, StateRefused
from liq.evolution.ecology.step import DecisionStep
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID, PositionTarget
from tests.ecology.test_native_account_metadata import _fresh_native_input


def _opened() -> native.NativeEcologyAccount:
    bindings, simulator = _fresh_native_input()
    assert bindings.first_period_start is not None
    opened = bindings.first_period_start - timedelta(seconds=1)
    opening = replace(
        bindings.opening, step=DecisionStep.restored(DecisionCursor(1.0, opened))
    )
    clock = replace(
        bindings.opening_clock,
        initial_native_index=1,
        opened_as_of=opened,
        opening_decision_index=0,
    )
    bindings = replace(bindings, opening=opening, opening_clock=clock)
    return native.NativeEcologyAccount.begin(bindings, fresh_simulator=simulator)


def _learned(account: native.NativeEcologyAccount, **changes: object) -> LearnedOrigin:
    base = LearnedOrigin(0, account.states[-1].as_of, 1, 0, account.agent.agent_id, 0)
    return replace(base, **changes)


def _target(account: native.NativeEcologyAccount, **changes: object) -> PositionTarget:
    base = PositionTarget(
        account.agent.agent_id, account.instrument, 0.25, account.states[-1].as_of
    )
    return replace(base, **changes)


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def test_a_queued_target_is_held_with_its_origin_until_superseded_or_withdrawn() -> (
    None
):
    account = _opened()
    first, second = _target(account), _target(account, target_exposure=0.5)
    origin = _learned(account)
    account.queue_target(first, origin=origin)
    assert account.pending == first
    account.queue_target(second, origin=origin)
    account.queue_target(None, origin=origin)
    assert account.pending is None
    assert [d.kind for d in account._queue_dispositions] == ["superseded", "withdrawn"]
    assert account._queued is None


@pytest.mark.parametrize(
    "case,code",
    [
        ("no origin", "PROVENANCE"),
        ("foreign agent", "OWNER"),
        ("foreign instrument", "OWNER"),
        ("book origin on a member", "PROVENANCE"),
        ("another member's origin", "PROVENANCE"),
        ("poisoned", "STATE"),
        ("closing", "STATE"),
    ],
)
def test_queueing_refuses_each_inconsistent_command(case: str, code: str) -> None:
    account = _opened()
    target, origin = _target(account), _learned(account)
    match case:
        case "no origin":
            origin = None
        case "foreign agent":
            target = _target(account, agent_id="other")
            origin = _learned(account, agent_id="other")
        case "foreign instrument":
            target = _target(account, instrument="other")
        case "book origin on a member":
            origin = BookOrigin(
                0, target.as_of, 1, 0, BOOK_ACCOUNT_ID, (("member", 0),)
            )
        case "another member's origin":
            origin = _learned(account, agent_id="other")
        case "poisoned":
            account._poisoned = True
        case "closing":
            account.close(
                target.as_of,
                origin=DepartureOrigin(0, target.as_of, 1, 0, target.agent_id, 0),
            )
    with _refused(code):
        account.queue_target(target, origin=origin)


def test_a_departure_cancels_the_frontier_and_holds_a_flat_target() -> None:
    account = _opened()
    as_of = account.states[-1].as_of
    account.queue_target(_target(account), origin=_learned(account))
    origin = DepartureOrigin(0, as_of, 1, 0, account.agent.agent_id, 0)
    account.close(as_of, origin=origin)
    assert account.pending == PositionTarget(
        account.agent.agent_id, account.instrument, 0.0, as_of
    )
    assert [d.kind for d in account._queue_dispositions] == ["departure"]
    assert isinstance(account._lifecycle, st.Closing)
    with _refused("STATE"):
        account.close(as_of, origin=origin)


@pytest.mark.parametrize("case", ["no origin", "clock", "owner", "poisoned"])
def test_a_departure_refuses_each_inconsistent_command(case: str) -> None:
    account = _opened()
    as_of = account.states[-1].as_of
    origin = DepartureOrigin(0, as_of, 1, 0, account.agent.agent_id, 0)
    code = "PROVENANCE"
    match case:
        case "no origin":
            origin = None
        case "clock":
            as_of = as_of + timedelta(seconds=1)
        case "owner":
            origin = replace(origin, agent_id="other")
        case "poisoned":
            account._poisoned, code = True, "STATE"
    with _refused(code):
        account.close(as_of, origin=origin)


def test_probe_preflight_admits_the_whole_parent_and_a_first_half_of_a_queued_target() -> (
    None
):
    account = _opened()
    account._preflight_admission(WholeParent())
    with _refused("PROVENANCE"):
        account._preflight_admission(FirstHalf())
    account.queue_target(_target(account), origin=_learned(account))
    account._preflight_admission(FirstHalf())


@pytest.mark.parametrize(
    "admission",
    [
        st.ProductionWhole(),
        st.TwoChildProbe(0, "first-admitted"),
        st.TwoChildProbe(0, "first-filled"),
    ],
)
def test_the_remaining_half_needs_a_first_filled_parent_with_a_residual(
    admission: st.ProductionWhole | st.TwoChildProbe,
) -> None:
    account = _opened()
    account._admission = admission
    with _refused("PROVENANCE"):
        account._preflight_admission(RemainingHalf())


def test_admitting_a_first_half_without_a_live_parent_is_refused() -> None:
    account = _opened()
    point = type("Point", (), {"admission": FirstHalf()})()
    with _refused("PROVENANCE"):
        account._admit(point.admission)  # type: ignore[arg-type]


def test_a_stateless_default_path_is_refused_as_profile() -> None:
    account = _opened()
    bar = None
    with _refused("PROFILE"):
        account._account_for_the_bar(bar, account.states[-1].as_of)  # type: ignore[arg-type]
    with _refused("PROFILE"):
        account._carry(1.0, 2.0)
    with _refused("PROFILE"):
        account._act_on_what_was_decided_a_bar_ago(bar, account.states[-1].as_of)  # type: ignore[arg-type]


def test_an_acting_point_accepts_the_eligible_variants_and_refuses_other_types() -> (
    None
):
    from tests.ecology.native_rig import Rig

    rig = Rig()
    for command in (FirstHalf(when_eligible=True), RemainingHalf(when_eligible=True)):
        assert rig.point(1, admission=command).admission == command
    with _refused("CLOCK"):
        rig.point(1, admission=object())  # type: ignore[arg-type]
