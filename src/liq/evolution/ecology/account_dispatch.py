"""Native-only handoffs within the existing population account visit."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from .account_factory import AccountBar, AccountClock, NativeAccounts
from .account_origin import (
    ActingPoint,
    BookOrigin,
    DepartureOrigin,
    LearnedOrigin,
    ShownOrigin,
    counter,
    rates_identity,
)
from .checkpoint_state import AccountsSnapshot, StateRefused
from .types import BOOK_ACCOUNT_ID, BarWindow

if TYPE_CHECKING:
    from .account_state import _EvaluationAccount


@dataclass(slots=True)
class NativeDispatch:
    """Own only transient visit bindings; the account remains the sole monetary owner."""

    selected: NativeAccounts
    _point: ActingPoint | None = field(default=None, init=False)
    _shown: ShownOrigin | None = field(default=None, init=False)
    _revisions: dict[str, int] = field(default_factory=dict, init=False)
    _book_bar: AccountBar | None = field(default=None, init=False)

    def enter(self, window: BarWindow, point: ActingPoint, driver_index: int) -> None:
        if (
            not counter(driver_index)
            or driver_index != self.selected.cursor.next_index
            or point.decision_index != driver_index
            or point.native_bar_index != driver_index
            or point.bar.period_end != window.as_of
            or tuple(window.bars) != (point.bar.instrument,)
            or window.bars[point.bar.instrument] != point.bar
        ):
            raise StateRefused("CLOCK")
        self._point, self._shown, self._book_bar = point, None, None
        self._revisions = {}

    def point(self) -> ActingPoint:
        if self._point is None:
            raise StateRefused("CLOCK")
        return self._point

    def opening_clock(
        self, owner_id: str, *, opened_at: datetime | None
    ) -> AccountClock:
        if owner_id != BOOK_ACCOUNT_ID and opened_at is None:
            return self.selected.first_clock
        point = self.point()
        if owner_id == BOOK_ACCOUNT_ID:
            if opened_at is not None:
                raise StateRefused("CLOCK")
            return AccountClock(
                point.native_bar_index,
                point.bar.period_start,
                None,
                point.decision_index,
                self.selected.first_clock.mapping_identity,
                False,
            )
        if opened_at != point.bar.period_end:
            raise StateRefused("CLOCK")
        return AccountClock(
            point.native_bar_index + 1,
            point.next_period_start,
            opened_at,
            point.decision_index,
            self.selected.first_clock.mapping_identity,
            point.source_exhausted,
        )

    def shown(self) -> None:
        actual, point = self.selected.population.shown_origin(), self.point()
        if (
            actual.decision_index != point.decision_index
            or actual.as_of != point.bar.period_end
        ):
            raise StateRefused("PROVENANCE")
        self._shown = actual
        self._revisions = dict(actual.member_revisions)

    def learned_origin(self, owner_id: str) -> LearnedOrigin:
        point = self.point()
        if self._shown is None or owner_id not in self._revisions:
            raise StateRefused("PROVENANCE")
        return LearnedOrigin(
            point.decision_index,
            point.bar.period_end,
            point.decision_index + 1,
            point.native_bar_index,
            owner_id,
            self._revisions[owner_id],
        )

    def book_origin(self, weighted: tuple[str, ...]) -> BookOrigin:
        point = self.point()
        shown = self._shown
        if shown is None or tuple(sorted(weighted)) != tuple(
            identity for identity, _ in shown.member_revisions
        ):
            raise StateRefused("PROVENANCE")
        return BookOrigin(
            point.decision_index,
            point.bar.period_end,
            point.decision_index + 1,
            point.native_bar_index,
            BOOK_ACCOUNT_ID,
            shown.member_revisions,
        )

    def departure_origin(self, owner_id: str, as_of: datetime) -> DepartureOrigin:
        point = self.point()
        if as_of != point.bar.period_end:
            raise StateRefused("CLOCK")
        revision = self.selected.population.learned_revision(owner_id)
        return DepartureOrigin(
            point.decision_index,
            as_of,
            point.decision_index + 1,
            point.native_bar_index,
            owner_id,
            revision,
        )

    def advance(self, account: _EvaluationAccount, *, closing: bool) -> bool:
        point = self.point()
        current = self.selected.factory.advance(account, point, closing=closing)
        if (
            not account.states
            or current.observation is not account.states[-1]
            or current.observation.agent_id != account.agent.agent_id
            or current.observation.as_of != point.bar.period_end
            or current.observation.equity != account.equity
            or current.observation.costs_charged != account.charged
            or dict(current.observation.exposures) != {account.instrument: account.held}
            or type(current.lifecycle_complete) is not bool
        ):
            raise StateRefused("STATE")
        if account.agent.agent_id == BOOK_ACCOUNT_ID:
            evidence = current.native_execution
            if evidence is None or (
                evidence.owner_id,
                evidence.instrument,
                evidence.decision_index,
                evidence.native_bar_index,
                evidence.period_start,
                evidence.period_end,
                evidence.source_content_hash,
                evidence.mapping_identity,
                evidence.fx_identity,
            ) != (
                BOOK_ACCOUNT_ID,
                account.instrument,
                point.decision_index,
                point.native_bar_index,
                point.bar.period_start,
                point.bar.period_end,
                point.source_binding,
                self.selected.first_clock.mapping_identity,
                rates_identity(point.fx_rates),
            ):
                raise StateRefused("PROVENANCE")
            earlier = None if len(account.states) < 2 else account.states[-2]
            if evidence.previous_period_end != (
                None if earlier is None else earlier.as_of
            ) or float(evidence.commissions_before) != (
                0.0 if earlier is None else earlier.costs_charged
            ):
                raise StateRefused("STATE")
            self._book_bar = current
        elif current.native_execution is not None:
            raise StateRefused("OWNER")
        return current.lifecycle_complete

    def book_bar(self, window: BarWindow) -> AccountBar:
        current, point = self._book_bar, self.point()
        if (
            current is None
            or window.as_of != point.bar.period_end
            or current.observation.as_of != window.as_of
            or tuple(window.bars) != (point.bar.instrument,)
            or window.bars[point.bar.instrument] != point.bar
        ):
            raise StateRefused("CLOCK")
        return current


def validate_rebound_clocks(
    saved: AccountsSnapshot,
    selected: NativeAccounts,
    clocks: Mapping[str, AccountClock],
) -> None:
    """Cross-bind captured opening roles to the selected immutable walk at restoration only."""
    first = selected.first_clock
    if type(first) is not AccountClock:
        raise StateRefused("CLOCK")
    AccountClock.__post_init__(first)
    if (
        first.initial_native_index != 0
        or first.opened_as_of is not None
        or first.opening_decision_index is not None
        or first.opening_at_source_eof
    ):
        raise StateRefused("CLOCK")
    report = selected.cursor.report()
    visits = report.visits
    if saved.cursor.previous_as_of != (None if not visits else visits[-1].as_of) or (
        saved.history is not None and saved.history != report
    ):
        raise StateRefused("CLOCK")
    opened = dict(saved.opened_at)
    for identity, clock in clocks.items():
        if type(clock) is not AccountClock:
            raise StateRefused("CLOCK")
        AccountClock.__post_init__(clock)
        if clock.mapping_identity != selected.first_clock.mapping_identity:
            raise StateRefused("PROVENANCE")
        if identity == BOOK_ACCOUNT_ID:
            index = clock.opening_decision_index
            if (
                index is None
                or index >= len(visits)
                or clock.initial_native_index != index
                or clock.opened_as_of is not None
                or clock.opening_at_source_eof
            ):
                raise StateRefused("CLOCK")
        elif opened[identity] is None:
            if clock != selected.first_clock:
                raise StateRefused("CLOCK")
            continue
        else:
            index = clock.opening_decision_index
            if (
                index is None
                or index >= len(visits)
                or clock.initial_native_index != index + 1
                or clock.opened_as_of != visits[index].as_of
                or clock.opened_as_of != opened[identity]
            ):
                raise StateRefused("CLOCK")
        first_index = clock.initial_native_index
        if first_index < len(visits) and (
            clock.first_period_start is None
            or not clock.first_period_start < visits[first_index].as_of
            or (
                first_index > 0
                and clock.first_period_start < visits[first_index - 1].as_of
            )
            or clock.opening_at_source_eof
        ):
            raise StateRefused("CLOCK")
