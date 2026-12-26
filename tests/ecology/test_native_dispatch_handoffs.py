"""Native visit handoffs bind each role to the one actual acting point, or refuse.

Nothing here is market data: the bar is a declared flat bar whose only job is to
carry a period, and no order is submitted or priced.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType, SimpleNamespace

import pytest

from liq.evolution.ecology.account_dispatch import (
    NativeDispatch,
    validate_rebound_clocks,
)
from liq.evolution.ecology.account_factory import (
    AccountBar,
    AccountClock,
    NativeAccounts,
    NativeBookExecution,
)
from liq.evolution.ecology.account_origin import (
    ActingPoint,
    BookOrigin,
    DepartureOrigin,
    LearnedOrigin,
    WholeParent,
    rates_identity,
)
from liq.evolution.ecology.adapters.native_account_factory import NativeAccountFactory
from liq.evolution.ecology.agent import PopulationState
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.config import EcologyConfig
from liq.evolution.ecology.driver import WalkCursor
from liq.evolution.ecology.population_accounts import PopulationAccounts
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID, AccountState, Bar, BarWindow
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_native_account_metadata import _fresh_native_input
from tests.ecology.test_native_dispatch import EmptySource, _unexpected_point

INSTRUMENT = "state-only"
START = datetime(2001, 1, 1, tzinfo=UTC)
END = START + timedelta(minutes=1)


def _bar(instrument: str = INSTRUMENT, end: datetime = END) -> Bar:
    return Bar(instrument, end - timedelta(minutes=1), end, 1.0, 1.0, 1.0, 1.0, 1.0)


def _window(bar: Bar | None = None, as_of: datetime = END) -> BarWindow:
    bar = bar or _bar()
    return BarWindow(
        as_of=as_of,
        segment_id="declared",
        segment_role="train",
        bars=MappingProxyType({bar.instrument: bar}),
        features=MappingProxyType({}),
        feature_schema_version="state-features-1",
    )


def _point(**changes: object) -> ActingPoint:
    base = ActingPoint(
        bar=_bar(),
        decision_index=0,
        native_bar_index=0,
        next_period_start=END,
        next_decision_as_of=END + timedelta(minutes=1),
        source_exhausted=False,
        source_binding="a" * 64,
        fx_rates={},
        admission=WholeParent(),
    )
    return replace(base, **changes)


@pytest.fixture
def selected() -> NativeAccounts:
    binding, supplied = _fresh_native_input()
    state = _accounts().population
    assert isinstance(state, PopulationState)
    return NativeAccounts(
        state,
        NativeAccountFactory(
            binding.cost_presentation,
            binding.context,
            supplied.config,
            binding.fx_rates,
        ),
        binding.opening_clock,
        EmptySource(),
        WalkCursor.start(EcologyConfig(run_id=binding.run_id)),
        _unexpected_point,
    )


@pytest.fixture
def entered(selected: NativeAccounts) -> NativeDispatch:
    dispatch = NativeDispatch(selected)
    dispatch.enter(_window(), _point(), 0)
    return dispatch


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def test_enter_binds_the_point_and_resets_the_visit(
    entered: NativeDispatch,
) -> None:
    assert entered.point() == _point()


def test_point_before_any_visit_is_refused_as_clock(selected: NativeAccounts) -> None:
    with _refused("CLOCK"):
        NativeDispatch(selected).point()


@pytest.mark.parametrize(
    "case",
    [
        "driver index not a counter",
        "driver index behind cursor",
        "decision index",
        "native index",
        "window clock",
        "window instruments",
        "window bar",
    ],
)
def test_enter_refuses_a_point_that_is_not_the_cursors_next(
    selected: NativeAccounts, case: str
) -> None:
    window, point, index = _window(), _point(), 0
    match case:
        case "driver index not a counter":
            index = -1
        case "driver index behind cursor":
            index = 1
        case "decision index":
            point = _point(decision_index=1)
        case "native index":
            point = _point(native_bar_index=1)
        case "window clock":
            window = _window(as_of=END + timedelta(minutes=1))
        case "window instruments":
            window = _window(_bar("other"))
        case "window bar":
            window = _window(replace(_bar(), high=2.0))
    with _refused("CLOCK"):
        NativeDispatch(selected).enter(window, point, index)


def test_a_member_opening_before_any_visit_takes_the_first_clock(
    selected: NativeAccounts,
) -> None:
    dispatch = NativeDispatch(selected)
    assert dispatch.opening_clock("member", opened_at=None) is selected.first_clock


def test_a_member_opens_after_the_bar_it_was_admitted_at(
    entered: NativeDispatch, selected: NativeAccounts
) -> None:
    assert entered.opening_clock("member", opened_at=END) == AccountClock(
        1,
        END,
        END,
        0,
        selected.first_clock.mapping_identity,
        False,
    )


def test_a_member_opening_at_another_instant_is_refused_as_clock(
    entered: NativeDispatch,
) -> None:
    with _refused("CLOCK"):
        entered.opening_clock("member", opened_at=START)


def test_the_book_opens_at_the_bar_start_and_never_with_an_opened_instant(
    entered: NativeDispatch, selected: NativeAccounts
) -> None:
    assert entered.opening_clock(BOOK_ACCOUNT_ID, opened_at=None) == AccountClock(
        0,
        START,
        None,
        0,
        selected.first_clock.mapping_identity,
        False,
    )
    with _refused("CLOCK"):
        entered.opening_clock(BOOK_ACCOUNT_ID, opened_at=END)


def test_roles_before_the_population_was_shown_are_refused_as_provenance(
    entered: NativeDispatch,
) -> None:
    with _refused("PROVENANCE"):
        entered.shown()
    with _refused("PROVENANCE"):
        entered.learned_origin("member")
    with _refused("PROVENANCE"):
        entered.book_origin(("member",))


def _shown(selected: NativeAccounts) -> NativeDispatch:
    dispatch = NativeDispatch(selected)
    dispatch.enter(_window(), _point(), 0)
    selected.population.step(_window(), INSTRUMENT)
    dispatch.shown()
    return dispatch


def test_the_shown_population_yields_learned_and_book_origins(
    selected: NativeAccounts,
) -> None:
    dispatch = _shown(selected)
    ids = selected.population.agent_ids()
    revision = dict(selected.population.shown_origin().member_revisions)[ids[0]]
    assert dispatch.learned_origin(ids[0]) == LearnedOrigin(
        0, END, 1, 0, ids[0], revision
    )
    book = dispatch.book_origin(tuple(reversed(ids)))
    assert isinstance(book, BookOrigin)
    assert book.member_revisions == selected.population.shown_origin().member_revisions
    with _refused("PROVENANCE"):
        dispatch.learned_origin("not-shown")
    with _refused("PROVENANCE"):
        dispatch.book_origin(ids[:1])


def test_shown_origin_at_another_decision_is_refused_as_provenance(
    selected: NativeAccounts,
) -> None:
    dispatch = NativeDispatch(selected)
    dispatch.enter(_window(), _point(), 0)
    selected.population.step(_window(), INSTRUMENT)
    dispatch._point = _point(decision_index=1)
    with _refused("PROVENANCE"):
        dispatch.shown()


def test_departure_origin_carries_the_last_learned_revision(
    entered: NativeDispatch, selected: NativeAccounts
) -> None:
    owner = selected.population.agent_ids()[0]
    revision = selected.population.learned_revision(owner)
    assert entered.departure_origin(owner, END) == DepartureOrigin(
        0, END, 1, 0, owner, revision
    )
    with _refused("CLOCK"):
        entered.departure_origin(owner, START)


def test_book_bar_before_the_book_advanced_is_refused_as_clock(
    entered: NativeDispatch,
) -> None:
    with _refused("CLOCK"):
        entered.book_bar(_window())


def _snapshot(selected: NativeAccounts):  # noqa: ANN202
    binding, _ = _fresh_native_input()
    ordinary = _accounts()
    owner = PopulationAccounts(
        selected.population,
        instrument=INSTRUMENT,
        sizer=ordinary.sizer,
        simulator=selected.factory.presentation,
        opening_equity=ordinary.opening_equity,
        native=selected,
    )
    return owner.snapshot(), binding.opening_clock


def test_rebound_clocks_of_the_fresh_selection_are_admitted(
    selected: NativeAccounts,
) -> None:
    saved, first = _snapshot(selected)
    clocks = {identity: first for identity, _ in saved.opened_at}
    validate_rebound_clocks(saved, selected, clocks)
    assert clocks


@pytest.mark.parametrize(
    "case,code",
    [
        ("first not a clock", "CLOCK"),
        ("first already advanced", "CLOCK"),
        ("cursor ahead of saved", "CLOCK"),
        ("history disagrees", "CLOCK"),
        ("clock type", "CLOCK"),
        ("mapping", "PROVENANCE"),
        ("opened member with the first clock", "CLOCK"),
        ("book without an opening decision", "CLOCK"),
    ],
)
def test_rebound_clocks_refuse_each_inconsistent_role(
    selected: NativeAccounts, case: str, code: str
) -> None:
    saved, first = _snapshot(selected)
    clocks = {identity: first for identity, _ in saved.opened_at}
    first_member = next(iter(clocks))
    match case:
        case "first not a clock":
            selected = replace(selected, first_clock=object())  # type: ignore[arg-type]
        case "first already advanced":
            selected = replace(
                selected, first_clock=replace(first, initial_native_index=1)
            )
        case "cursor ahead of saved":
            saved = replace(saved, cursor=replace(saved.cursor, previous_as_of=END))
        case "history disagrees":
            saved = replace(
                saved,
                history=replace(selected.cursor.report(), run_id="another-run"),
            )
        case "clock type":
            clocks[first_member] = object()  # type: ignore[assignment]
        case "mapping":
            clocks[first_member] = replace(first, mapping_identity="elsewhere")
        case "opened member with the first clock":
            saved = replace(
                saved,
                opened_at=tuple((i, END) for i, _ in saved.opened_at),
            )
        case "book without an opening decision":
            clocks[BOOK_ACCOUNT_ID] = first
    with _refused(code):
        validate_rebound_clocks(saved, selected, clocks)


class _Factory:
    """Return the account bar a case supplies, whatever account is advanced."""

    def __init__(self, bar: AccountBar) -> None:
        self.bar = bar

    def advance(
        self, account: object, point: ActingPoint, *, closing: bool
    ) -> AccountBar:
        return self.bar


def _account(owner: str, count: int = 1) -> SimpleNamespace:
    states = tuple(
        AccountState(
            owner,
            END - (count - 1 - i) * timedelta(minutes=1),
            1.0,
            MappingProxyType({INSTRUMENT: 0.0}),
            0.0,
        )
        for i in range(count)
    )
    return SimpleNamespace(
        agent=SimpleNamespace(agent_id=owner),
        states=list(states),
        equity=1.0,
        charged=0.0,
        held=0.0,
        instrument=INSTRUMENT,
    )


def _evidence(selected: NativeAccounts, point: ActingPoint, **changes: object):
    base = NativeBookExecution(
        BOOK_ACCOUNT_ID,
        INSTRUMENT,
        point.decision_index,
        point.native_bar_index,
        point.bar.period_start,
        point.bar.period_end,
        point.source_binding,
        selected.first_clock.mapping_identity,
        rates_identity(point.fx_rates),
        None,
        None,
        None,
        Decimal(1),
        Decimal(1),
        Decimal(0),
        Decimal(0),
        Decimal(1),
        Decimal(1),
        Decimal(0),
        Decimal(0),
        (),
    )
    return replace(base, **changes)


def _dispatch_with(selected: NativeAccounts, bar: AccountBar) -> NativeDispatch:
    selected = replace(selected, factory=_Factory(bar))
    dispatch = NativeDispatch(selected)
    dispatch.enter(_window(), _point(), 0)
    return dispatch


def test_a_member_advance_reports_its_lifecycle_and_carries_no_book_evidence(
    selected: NativeAccounts,
) -> None:
    account = _account("member")
    bar = AccountBar(account.states[-1], True, None)
    assert _dispatch_with(selected, bar).advance(account, closing=True) is True


@pytest.mark.parametrize(
    "case,code",
    [
        ("member with book evidence", "OWNER"),
        ("observation is not the latest state", "STATE"),
        ("observation owner", "STATE"),
        ("observation clock", "STATE"),
        ("equity", "STATE"),
        ("charged", "STATE"),
        ("exposure", "STATE"),
        ("lifecycle flag", "STATE"),
        ("book without evidence", "PROVENANCE"),
        ("book evidence identity", "PROVENANCE"),
        ("book previous clock", "STATE"),
        ("book commissions before", "STATE"),
    ],
)
def test_an_advance_refuses_each_inconsistent_account_bar(
    selected: NativeAccounts, case: str, code: str
) -> None:
    point = _point()
    owner = BOOK_ACCOUNT_ID if case.startswith("book") else "member"
    account = _account(owner)
    state = account.states[-1]
    observation, lifecycle, evidence = state, False, None
    if owner == BOOK_ACCOUNT_ID and case != "book without evidence":
        evidence = _evidence(selected, point)
    match case:
        case "member with book evidence":
            evidence = _evidence(selected, point)
        case "observation is not the latest state":
            observation = replace(state, equity=2.0)
        case "observation owner":
            observation = replace(state, agent_id="other")
            account.states[-1] = observation
        case "observation clock":
            observation = replace(state, as_of=state.as_of - timedelta(seconds=1))
            account.states[-1] = observation
        case "equity":
            account.equity = 2.0
        case "charged":
            account.charged = 1.0
        case "exposure":
            account.held = 0.5
        case "lifecycle flag":
            lifecycle = 1
        case "book evidence identity":
            evidence = _evidence(selected, point, source_content_hash="b" * 64)
        case "book previous clock":
            evidence = _evidence(selected, point, previous_period_end=END)
        case "book commissions before":
            evidence = _evidence(selected, point, commissions_before=Decimal(1))
    dispatch = _dispatch_with(selected, AccountBar(observation, lifecycle, evidence))
    with _refused(code):
        dispatch.advance(account, closing=False)


def test_a_book_advance_is_kept_for_the_visits_book_bar(
    selected: NativeAccounts,
) -> None:
    point = _point()
    account = _account(BOOK_ACCOUNT_ID)
    bar = AccountBar(account.states[-1], False, _evidence(selected, point))
    dispatch = _dispatch_with(selected, bar)
    assert dispatch.advance(account, closing=False) is False
    assert dispatch.book_bar(_window()) is bar
    with _refused("CLOCK"):
        dispatch.book_bar(_window(as_of=END + timedelta(minutes=1)))


def test_a_book_advance_with_an_earlier_state_binds_that_states_clock_and_costs(
    selected: NativeAccounts,
) -> None:
    point = _point()
    account = _account(BOOK_ACCOUNT_ID, count=2)
    evidence = _evidence(selected, point, previous_period_end=account.states[0].as_of)
    bar = AccountBar(account.states[-1], False, evidence)
    assert _dispatch_with(selected, bar).advance(account, closing=False) is False
