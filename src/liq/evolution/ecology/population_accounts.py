"""Evaluation accounts for a population that turns over while it walks.

Every living agent keeps its own evaluation account, at the same normalised
notional, opened when the agent is born and closed when it dies. What this
module adds to the account is only what a changing population needs: who has an
account, the order a decision point is taken in for all of them at once, and the
point inside that order where who is alive may change.

**One driver, not two.** This is the only thing that advances an evaluation
account through a decision point. One agent evaluated on its own in
:func:`~liq.evolution.ecology.accounts.evaluate` is a population of one driven
here, never a second loop over the same account: two drivers of one account
can drift into two orders, and only one of them would be the one checked.

**One order, not a second one.** A decision point is taken by the shared
:class:`~liq.evolution.ecology.step.DecisionStep`, once for the whole population:
settle what the last reading earned, account for the bar, then decide. Every
account is handed the same step, so each carries what it held over the gap from
the same previous close the population settled against, and each account's own
accounting — carry into the open, act on the target formed a bar ago, carry to
the close, publish — is the account class's, unchanged. Settling and deciding are
population-wide because the population's rule is: one observation shows every
living agent what its last reading earned, and one step forms every living
agent's next wish.

**Where turnover happens.** Between accounting for the bar and deciding at it. By
then every reading has been settled, so the population may admit and cull, and
every account has published the bar, so a turnover decision reads accounts as
they stand at this decision point and nothing later. An agent born there opens
its account at that instant and forms its first wish at the same decision point
as everyone else; an agent that dies there forms none.

**One exit.** A death holds a flat target for the next bar, through the account's
own :meth:`~liq.evolution.ecology.account_state._EvaluationAccount.close`. The
next bar acts on it like any target — at that bar's open, under the scenario the
execution model was handed, charged once — and the account is final after it.
This module is never told why an agent died: a cull and a retirement are closed
by the same call, so the kind of a death cannot become a branch in accounting.

**The reference goes to the population.** Once per decision point after a
pass's first, before turnover, the instrument's close-to-close return over that
decision point is appended to the population's reference history — the series
every agent's beta descriptor is estimated against. It is computed from the
prices the accounts were just marked on, never re-read from a bar source, and
it lines up with every agent's outcomes because each living agent records an
outcome at every decision point after its first.

**The book is kept beside the accounts, when an allocation is passed.** Once
per decision point, after turnover and before the population decides, the
allocation is handed exactly the living, which is the instant its weights are
updated at. After the decision it is handed what every living agent's mandate
permitted it — the target formed now, or, where a wish was refused, what it was
last permitted, flat before anything was — and the aggregate book's own account,
and it returns the book's target. That target is acted on at the next bar, like
any agent's, through the same execution model and the same account class, under
the book's reserved identity; it is never acted on at the bar it was formed at.
The book reads no agent's account, and no agent's account reads the book. With
no allocation passed there is no book, and the walk is the one above.

**The fixed-share allocation.** :class:`FixedShareAllocation` is the hook the
steady-state loop allocates through. At the update instant it reads what the
accounts recorded at this decision point and nothing else — each living
agent's own outcome and the instrument's reference return, as
:meth:`PopulationAccounts.recorded` holds them — and updates the one
aggregator over exactly the living. At the book instant it hands the book's
ledger those weights and what the living were permitted, and returns the
target the ledger sent. It reads no wish, fill, holding, fitness figure,
descriptor or record entry, and holds plain values only.

**Outcomes go to their own agent.** Each account's per-bar outcome — the change in
its equity from the state it last published — is appended to that agent's own
outcome history in the population, and to nobody else's. An account opened at a
birth publishes its opening state at the birth instant, so an agent of any age
has exactly as many outcomes as bars it has lived.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, get_args

import numpy as np

from liq.evolution.ecology.account_dispatch import (
    NativeDispatch,
    validate_rebound_clocks,
)
from liq.evolution.ecology.account_factory import (
    AccountBar,
    AccountClock,
    AccountOpening,
    DecodedAccountFactory,
    NativeAccounts,
)
from liq.evolution.ecology.account_origin import ActingPoint, DepartureOrigin
from liq.evolution.ecology.book_ledger import BookLedger, BookRow
from liq.evolution.ecology.config import EcologyConfig
from liq.evolution.ecology.driver import WalkCursor, WalkReport, walk
from liq.evolution.ecology.errors import EcologyError
from liq.evolution.ecology.fixed_share import FixedShare, FixedShareState
from liq.evolution.ecology.logctx import SILENT, RunLog
from liq.evolution.ecology.ports import (
    BarSource,
    ExecutionSimulator,
    PortfolioRisk,
    RiskSizer,
)
from liq.evolution.ecology.step import DecisionStep, what_the_reading_earned
from liq.evolution.ecology.types import (
    BOOK_ACCOUNT_ID,
    AccountState,
    AgentId,
    Bar,
    BarWindow,
    InstrumentId,
    Intent,
    PositionTarget,
    UtcTimestamp,
)

from .account_snapshot_capture import AccountSnapshotCapture
from .account_state import Evaluation, _EvaluationAccount
from .accounts import FLAT
from .checkpoint_state import (
    AccountSnapshot,
    AccountsSnapshot,
    AllocationSnapshot,
    NativeProfile,
    StateRefused,
    within_clock,
)

__all__ = [
    "AllocationHook",
    "AllocationRecord",
    "FixedShareAllocation",
    "PopulationAccounts",
    "PopulationEvaluation",
    "Recorded",
    "SettledPopulationWide",
]


class SettledPopulationWide(EcologyError):
    """One member of a population was asked to settle on its own.

    A population's readings are settled by one observation for every living
    agent; an agent shown its outcome alone would leave the rest a bar behind.
    """


class _Decided(Protocol):
    """What a population formed at one decision point, as an account reads it."""

    @property
    def agent_ids(self) -> tuple[AgentId, ...]:
        """Who the wishes belong to, positionally."""
        ...

    def intents(self) -> tuple[Intent, ...]:
        """Every wish formed, aligned with :attr:`agent_ids`."""
        ...


class _Accounted(Protocol):
    """What the accounts need of the population whose wishes they run.

    The living agents, one settlement of all of them, one decision for all of
    them, and somewhere to write down what each account now holds and what each
    bar earned it. :class:`~liq.evolution.ecology.agent.PopulationState` is one;
    a single agent evaluated alone is another, of one member.
    """

    def agent_ids(self) -> tuple[AgentId, ...]:
        """The living agents, in the order they are accounted."""
        ...

    def observe(self, as_of: UtcTimestamp, outcomes: Mapping[AgentId, float]) -> object:
        """Show every living agent what its last reading earned."""
        ...

    def hold(self, agent_id: AgentId, exposure: float) -> None:
        """Record what one agent's account now holds."""
        ...

    def record_outcome(self, agent_id: AgentId, value: float) -> None:
        """Record what one bar earned one agent's account."""
        ...

    def record_reference_return(self, value: float) -> None:
        """Record the traded instrument's return over one decision point."""
        ...

    def step(self, window: BarWindow, instrument: InstrumentId) -> _Decided:
        """Form every living agent's wish at ``window``."""
        ...


def _no_turnover(window: BarWindow) -> None:
    """Change nobody at a decision point."""


class AllocationHook(Protocol):
    """Where the aggregate book is allocated and formed, at a decision point.

    Two instants, each once per decision point. :meth:`allocate` is called
    after settlement and the trigger's turnover, and before the population
    decides, with exactly the living: the instant the allocation's weights are
    updated at. :meth:`book` is called after the decision, with what each
    living agent was permitted, and returns the book's target, which the next
    bar acts on.
    """

    def allocate(self, window: BarWindow, living: tuple[AgentId, ...]) -> None:
        """Update the allocation at ``window``, over exactly ``living``."""
        ...

    def book(
        self,
        window: BarWindow,
        permitted: Mapping[AgentId, float],
        account: AccountState,
    ) -> PositionTarget | None:
        """Return the book's target formed at ``window``, or ``None`` to send none.

        Args:
            window: The decision point.
            permitted: Every living agent to the exposure its mandate permits
                it, as a fraction of its own equity, which the book reads as a
                fraction of the capital it allocates the agent.
            account: The book's own account, as published at ``window``.
        """
        ...


@dataclass(frozen=True)
class PopulationEvaluation:
    """What every account did over one pass, alive or dead at its end.

    Attributes:
        accounts: Every account opened during the pass, by agent, in the order
            the accounts were opened: founders first, then each birth.
        opened_at: The instant each account opened at, or ``None`` for a
            founder, whose account opened before the walk began.
        closed_at: The instant each dead agent's closing bar was accounted at,
            after which its account took no further state. An agent dead at the
            pass's last decision point has no closing bar and is absent.
        history: What the pass covered, as the walk reported it.
        book: The aggregate book's account over the pass, or ``None`` where
            no allocation was passed and there is no book.
    """

    accounts: Mapping[AgentId, Evaluation]
    opened_at: Mapping[AgentId, UtcTimestamp | None]
    closed_at: Mapping[AgentId, UtcTimestamp]
    history: WalkReport
    book: Evaluation | None = None


@dataclass(frozen=True)
class Recorded:
    """What the accounts recorded at one decision point, before anyone decides at it.

    Attributes:
        as_of: The decision instant (UTC), or ``None`` before the first.
        outcomes: Each agent that recorded an outcome there, to that outcome:
            the change in its account's equity over the bar just accounted.
            Founders at a pass's first decision point and agents born there
            have none.
        reference: The instrument's return over the decision point, or
            ``None`` at a pass's first, which has no previous close.
    """

    as_of: UtcTimestamp | None
    outcomes: Mapping[AgentId, float]
    reference: float | None


_NOTHING_RECORDED = Recorded(as_of=None, outcomes=MappingProxyType({}), reference=None)


def _detached_recorded(record: Recorded) -> Recorded:
    if not all(math.isfinite(value) for value in record.outcomes.values()) or (
        record.reference is not None and not math.isfinite(record.reference)
    ):
        raise StateRefused("STATE")
    return Recorded(
        record.as_of, MappingProxyType(dict(record.outcomes)), record.reference
    )


@dataclass(frozen=True)
class _Member:
    """One living agent as its account sees it: its identity and its last wish.

    The wish is read from the step the population took at this decision point,
    so an account forms its target from what the population's rule formed for
    that agent and nothing is formed twice.
    """

    agent_id: AgentId
    accounts: PopulationAccounts

    def intend(self, window: BarWindow, instrument: InstrumentId) -> Intent:
        """Return the wish the population formed for this agent at this decision point."""
        del window, instrument
        return self.accounts.wish(self.agent_id)

    def observe(self, as_of: UtcTimestamp, outcome: float) -> object:
        """Refuse: a population is settled as one, never through one member."""
        del outcome
        raise SettledPopulationWide(
            f"{self.agent_id!r} was asked to settle alone at {as_of.isoformat()}; "
            "a population's readings are settled by one observation of every "
            "living agent"
        )


def _same_weights(left: FixedShareState, right: FixedShareState) -> bool:
    return (
        left.agent_ids,
        left.count,
        left.sum_of_squares,
        left.weights.tobytes(),
    ) == (right.agent_ids, right.count, right.sum_of_squares, right.weights.tobytes())


class PopulationAccounts:
    """One evaluation account per agent, opened at birth and closed at death.

    Args:
        population: Whose wishes are run. Its living agents at construction are
            the founders, and each gets an account at once.
        instrument: The single instrument every account follows.
        sizer: The mandate, applied to each account's wishes.
        simulator: The execution model every account acts and is charged
            through, under the scenario it was handed by name.
        opening_equity: What every account opens with, founders and births
            alike, in normalised notional units.
        log: Where each account's boundary crossings are written.

    Raises:
        ValueError: If accounts would open with nothing.
    """

    def __init__(
        self,
        population: _Accounted,
        *,
        instrument: InstrumentId,
        sizer: RiskSizer,
        simulator: ExecutionSimulator,
        opening_equity: float,
        log: RunLog = SILENT,
        native: NativeAccounts | None = None,
    ) -> None:
        self._bind(
            population,
            instrument=instrument,
            sizer=sizer,
            simulator=simulator,
            opening_equity=opening_equity,
            log=log,
            native=native,
        )
        if native is not None and (
            native.cursor.next_index != 0
            or native.first_clock.initial_native_index != 0
            or native.first_clock.opened_as_of is not None
            or native.first_clock.opening_decision_index is not None
            or native.first_clock.opening_at_source_eof
        ):
            raise StateRefused("CLOCK")
        for agent_id in population.agent_ids():
            self._accounts[agent_id] = self._account(agent_id)
            self._opened_at[agent_id] = None

    def _bind(
        self,
        population: _Accounted,
        *,
        instrument: InstrumentId,
        sizer: RiskSizer,
        simulator: ExecutionSimulator,
        opening_equity: float,
        log: RunLog = SILENT,
        native: NativeAccounts | None = None,
    ) -> None:
        if opening_equity <= 0.0:
            raise ValueError(
                f"an evaluation account must open with something: {opening_equity} "
                "leaves no notional for an exposure to be a fraction of and no "
                "figure for a score to be earned on"
            )
        if native is not None:
            # Native entry occurs after module binding, avoiding the import-order cycle.
            from .agent import PopulationState

            if (
                not isinstance(population, PopulationState)
                or native.population is not population
            ):
                raise StateRefused("OWNER")
            if native.factory.presentation is not simulator:
                raise StateRefused("PROVENANCE")
        self._native = None if native is None else NativeDispatch(native)
        self.population = population
        self.instrument = instrument
        self.sizer = sizer
        self.simulator = simulator
        self.opening_equity = opening_equity
        self.log = log
        self.step = DecisionStep()
        self._accounts: dict[AgentId, _EvaluationAccount] = {}
        self._opened_at: dict[AgentId, UtcTimestamp | None] = {}
        self._closing: set[AgentId] = set()
        self._closed_at: dict[AgentId, UtcTimestamp] = {}
        self._wishes: Mapping[AgentId, Intent] = MappingProxyType({})
        self._permitted: Mapping[AgentId, float] = MappingProxyType({})
        self._book: _EvaluationAccount | None = None
        self._history: WalkReport | None = None
        self._active_cursor: WalkCursor | None = None
        self._active_source: BarSource | None = None
        self._at_decision_boundary = False
        self._walk_failed = False
        self._recorded: Recorded = _NOTHING_RECORDED

    def require_native_selection(self, selected: NativeAccounts) -> None:
        """Require the exact native selection held by this account owner."""
        if self._walk_failed:
            raise StateRefused("STATE")
        if self._native is None:
            raise StateRefused("PROFILE")
        if self._native.selected is not selected:
            raise StateRefused("PROVENANCE")

    def require_account_selection(self, selected: NativeAccounts | None) -> None:
        """Require the actual normalized profile or the identical native selection."""
        if self._walk_failed:
            raise StateRefused("STATE")
        if selected is None:
            if self._native is not None:
                raise StateRefused("PROFILE")
        else:
            self.require_native_selection(selected)

    def require_decision_boundary(self, cursor: WalkCursor) -> None:
        """Require the actual active completed-decision cursor before capture."""
        if self._walk_failed or not self._at_decision_boundary:
            raise StateRefused("STATE")
        if self._active_cursor is None or self._active_cursor is not cursor:
            raise StateRefused("CLOCK")

    def require_capture_source(self, source: BarSource, cursor: WalkCursor) -> None:
        """Require this completed callback's exact source and cursor without reading."""
        self.require_decision_boundary(cursor)
        if self._active_source is not source:
            raise StateRefused("PROVENANCE")

    def snapshot(
        self, *, capture: AccountSnapshotCapture | None = None
    ) -> AccountsSnapshot:
        """Detach every active, closing and closed account with its shared clock."""
        if self._walk_failed or (
            self._active_cursor is not None and not self._at_decision_boundary
        ):
            raise StateRefused("STATE")
        return AccountsSnapshot(
            self.instrument,
            self.opening_equity,
            self.step.snapshot(),
            tuple(
                (
                    self._accounts[identity].snapshot()
                    if capture is None
                    else self._accounts[identity].snapshot(capture=capture)
                )
                for identity in sorted(self._accounts)
            ),
            tuple(sorted(self._opened_at.items())),
            tuple(sorted(self._closing)),
            tuple(sorted(self._closed_at.items())),
            tuple(sorted(self._wishes.items())),
            tuple(sorted(self._permitted.items())),
            None
            if self._book is None
            else (
                self._book.snapshot()
                if capture is None
                else self._book.snapshot(capture=capture)
            ),
            self._history
            if self._active_cursor is None
            else self._active_cursor.report(),
            _detached_recorded(self._recorded),
        )

    @classmethod
    def restored(
        cls,
        saved: AccountsSnapshot,
        *,
        population: _Accounted,
        sizer: RiskSizer,
        simulator: ExecutionSimulator,
        log: RunLog = SILENT,
        native: NativeAccounts | None = None,
        opening_clocks: Mapping[AgentId, AccountClock] | None = None,
        decoded_states: Mapping[AgentId, object] | None = None,
    ) -> PopulationAccounts:
        """Rebind detached candidates only after identity and lifecycle validation."""
        identities = tuple(member.agent_id for member in saved.members)
        if decoded_states is not None:
            cls._require_decoded_slots(saved, native, opening_clocks, decoded_states)
        members = set(identities)
        if (
            identities != tuple(sorted(members))
            or not members
            or BOOK_ACCOUNT_ID in members
        ):
            raise StateRefused("OWNER")
        opened, closed = dict(saved.opened_at), dict(saved.closed_at)
        closing = set(saved.closing)
        if (
            saved.opened_at != tuple(sorted(opened.items()))
            or set(opened) != members
            or saved.closed_at != tuple(sorted(closed.items()))
            or saved.closing != tuple(sorted(closing))
            or not closing <= members
            or not set(closed) <= members
            or closing & set(closed)
        ):
            raise StateRefused("OWNER")
        living = set(population.agent_ids())
        if members - closing - set(closed) != living:
            raise StateRefused("OWNER")
        restored_clock = DecisionStep.restored(saved.cursor)
        clock = restored_clock.previous_as_of
        if any(
            instant is not None and not within_clock(instant, clock)
            for instant in opened.values()
        ):
            raise StateRefused("CLOCK")
        for member in saved.members:
            opened_at = opened[member.agent_id]
            if opened_at is not None and (
                not member.states or member.states[0].as_of != opened_at
            ):
                raise StateRefused("CLOCK")
            if member.agent_id in closed:
                closed_at = closed[member.agent_id]
                if not within_clock(closed_at, clock) or (
                    opened_at is not None and closed_at < opened_at
                ):
                    raise StateRefused("CLOCK")
                if (
                    not member.states
                    or member.states[-1].as_of != closed_at
                    or member.pending is not None
                ):
                    raise StateRefused("CLOCK")
        if (
            any(member.instrument != saved.instrument for member in saved.members)
            or saved.opening_equity <= 0.0
            or not math.isfinite(saved.opening_equity)
        ):
            raise StateRefused("STATE")
        wishes, permitted = dict(saved.wishes), dict(saved.permitted)
        if (
            saved.wishes != tuple(sorted(wishes.items()))
            or saved.permitted != tuple(sorted(permitted.items()))
            or not set(wishes) <= living
            or not set(permitted) <= living
            or any(key != wish.agent_id for key, wish in wishes.items())
            or not all(math.isfinite(value) for value in permitted.values())
        ):
            raise StateRefused("OWNER")
        expected_clocks = members | (set() if saved.book is None else {BOOK_ACCOUNT_ID})
        if (native is None) != (opening_clocks is None) or (
            opening_clocks is not None and set(opening_clocks) != expected_clocks
        ):
            raise StateRefused("PROVENANCE")
        if native is not None and opening_clocks is not None:
            validate_rebound_clocks(saved, native, opening_clocks)
        candidate = cls.__new__(cls)
        candidate._bind(
            population,
            instrument=saved.instrument,
            sizer=sizer,
            simulator=simulator,
            opening_equity=saved.opening_equity,
            log=log,
            native=native,
        )
        candidate.step = restored_clock

        candidate._accounts = {
            held.agent_id: candidate._rebind(
                held, native, opening_clocks, decoded_states
            )
            for held in saved.members
        }
        if saved.book is not None:
            if (
                saved.book.agent_id != BOOK_ACCOUNT_ID
                or saved.book.instrument != saved.instrument
            ):
                raise StateRefused("OWNER")
            candidate._book = candidate._rebind(
                saved.book, native, opening_clocks, decoded_states
            )
        candidate._opened_at, candidate._closed_at = opened, closed
        candidate._closing = closing
        candidate._wishes, candidate._permitted = (
            MappingProxyType(wishes),
            MappingProxyType(permitted),
        )
        candidate._history = saved.history
        candidate._recorded = _detached_recorded(saved.recorded)
        return candidate

    @staticmethod
    def _require_decoded_slots(
        saved: AccountsSnapshot,
        native: NativeAccounts | None,
        opening_clocks: Mapping[AgentId, AccountClock] | None,
        decoded_states: Mapping[AgentId, object],
    ) -> None:
        """Admit canonical transport slots before allocating an account candidate."""
        identities = tuple(member.agent_id for member in saved.members)
        if any(type(key) is not str or not key for key in identities) or (
            not identities
            or identities != tuple(sorted(set(identities)))
            or BOOK_ACCOUNT_ID in identities
        ):
            raise StateRefused("OWNER")
        if saved.book is not None and (
            saved.book.agent_id != BOOK_ACCOUNT_ID
            or saved.book.instrument != saved.instrument
        ):
            raise StateRefused("OWNER")
        if native is None or not isinstance(native.factory, DecodedAccountFactory):
            raise StateRefused("PROFILE")
        expected = identities + (() if saved.book is None else (BOOK_ACCOUNT_ID,))
        if opening_clocks is None or set(opening_clocks) != set(expected):
            raise StateRefused("PROVENANCE")
        slots = tuple(decoded_states)
        if any(type(key) is not str or not key for key in slots) or slots != expected:
            raise StateRefused("OWNER")
        owners = saved.members + (() if saved.book is None else (saved.book,))
        if any(decoded_states[key] is None for key in slots) or any(
            member.native_fragment is None
            or member.accounting_profile not in get_args(NativeProfile)
            for member in owners
        ):
            raise StateRefused("PROFILE")

    def _rebind(
        self,
        held: AccountSnapshot,
        native: NativeAccounts | None,
        opening_clocks: Mapping[AgentId, AccountClock] | None,
        decoded_states: Mapping[AgentId, object] | None,
    ) -> _EvaluationAccount:
        """Rebind one saved owner with its original opening and independent clock."""
        opening = self._opening(held.agent_id)
        if native is not None and opening_clocks is not None:
            if decoded_states is not None:
                if not isinstance(native.factory, DecodedAccountFactory):
                    raise StateRefused("PROFILE")
                return native.factory.restore_decoded(
                    held,
                    decoded_states[held.agent_id],
                    opening=opening,
                    clock=opening_clocks[held.agent_id],
                )
            return native.factory.restore(
                held, opening=opening, clock=opening_clocks[held.agent_id]
            )
        return _EvaluationAccount.restored(
            held,
            agent=opening.agent,
            sizer=self.sizer,
            simulator=self.simulator,
            step=self.step,
            log=self.log,
        )

    def recorded(self) -> Recorded:
        """What the latest decision point recorded: outcomes and the reference return."""
        return self._recorded

    def member(self, agent_id: AgentId) -> _Member:
        """The member an account's wishes are read through."""
        return _Member(agent_id=agent_id, accounts=self)

    def wish(self, agent_id: AgentId) -> Intent:
        """The wish the population formed for ``agent_id`` at the current decision point."""
        return self._wishes[agent_id]

    def open(self, agent_id: AgentId, *, as_of: UtcTimestamp) -> None:
        """Open an account for an agent just admitted, at the founders' notional.

        Raises:
            KeyError: If the agent is not alive in the population.
            ValueError: If the agent already has an account.
        """
        if self._walk_failed:
            raise StateRefused("STATE")
        if agent_id not in self.population.agent_ids():
            raise KeyError(
                f"{agent_id!r} is not alive; an account is opened for an agent the "
                "population has admitted"
            )
        if agent_id in self._accounts:
            raise ValueError(f"{agent_id!r} already has an account")
        account = self._account(agent_id, opened_at=as_of)
        if self._native is None:
            account.opened_at(as_of)
        self._accounts[agent_id] = account
        self._opened_at[agent_id] = as_of

    def close(
        self,
        agent_id: AgentId,
        *,
        as_of: UtcTimestamp,
        origin: DepartureOrigin | None = None,
    ) -> None:
        """Close a dead agent's account at the next bar, whatever it died of.

        Raises:
            KeyError: If the agent never had an account.
            ValueError: If the agent is still alive, or its account is already
                closing or closed.
        """
        if self._walk_failed:
            raise StateRefused("STATE")
        if agent_id not in self._accounts:
            raise KeyError(f"{agent_id!r} has no account to close")
        if agent_id in self.population.agent_ids():
            raise ValueError(
                f"{agent_id!r} is still alive; an account is closed for an agent "
                "the population has removed"
            )
        if agent_id in self._closing or agent_id in self._closed_at:
            raise ValueError(f"{agent_id!r}'s account is already closed")
        if self._native is None:
            if origin is not None:
                raise StateRefused("PROFILE")
            self._accounts[agent_id].close(as_of)
        else:
            if origin is None or origin.as_of != as_of:
                raise StateRefused("PROVENANCE")
            self._native.selected.factory.depart(
                self._accounts[agent_id], origin=origin
            )
        self._closing.add(agent_id)

    def run(
        self,
        source: BarSource,
        config: EcologyConfig,
        *,
        turnover: Callable[[BarWindow], None] = _no_turnover,
        allocation: AllocationHook | None = None,
        cursor: WalkCursor | None = None,
        point_for: Callable[[BarWindow, int], ActingPoint] | None = None,
        on_decision: Callable[[BarWindow, WalkCursor], None] | None = None,
    ) -> PopulationEvaluation:
        """Walk ``source`` once, every account advanced at every decision point."""
        if self._native is None:
            if point_for is not None:
                raise StateRefused("PROFILE")
            actual_cursor = WalkCursor.start(config) if cursor is None else cursor
        else:
            selected = self._native.selected
            if (
                source is not selected.source
                or (cursor is not None and cursor is not selected.cursor)
                or (point_for is not None and point_for != selected.point_for)
            ):
                raise StateRefused("PROVENANCE")
            actual_cursor, point_for = selected.cursor, selected.point_for

        def visit(window: BarWindow) -> None:
            if point_for is None:
                self.visit(window, turnover=turnover, allocation=allocation)
            else:
                point = point_for(window, actual_cursor.next_index)
                self.visit(
                    window,
                    turnover=turnover,
                    allocation=allocation,
                    point=point,
                    driver_index=actual_cursor.next_index,
                )

        def completed(window: BarWindow, current: WalkCursor) -> None:
            assert on_decision is not None
            self._at_decision_boundary = True
            try:
                on_decision(window, current)
            finally:
                self._at_decision_boundary = False

        if self._walk_failed or self._active_cursor is not None:
            raise StateRefused("STATE")
        self._active_cursor = actual_cursor
        self._active_source = source
        completed_walk = False
        try:
            self._history = walk(
                source,
                config,
                visit=visit,
                log=self.log,
                cursor=actual_cursor,
                on_decision=None if on_decision is None else completed,
            )
            completed_walk = True
        finally:
            self._active_cursor = None
            self._active_source = None
            self._walk_failed = not completed_walk
        return PopulationEvaluation(
            accounts=MappingProxyType(
                {agent_id: self.evaluation(agent_id) for agent_id in self._accounts}
            ),
            opened_at=MappingProxyType(dict(self._opened_at)),
            closed_at=MappingProxyType(dict(self._closed_at)),
            history=self._history,
            book=None if self._book is None else self._evaluated(self._book),
        )

    def evaluation(self, agent_id: AgentId) -> Evaluation:
        """One agent's account as it stands, alive or dead."""
        return self._evaluated(self._accounts[agent_id])

    def _evaluated(self, account: _EvaluationAccount) -> Evaluation:
        history = self._history or WalkReport(
            run_id="", visits=(), crossings=(), window_carries_across_segments=True
        )
        return account.evaluation(history, opening_equity=self.opening_equity)

    def visit(
        self,
        window: BarWindow,
        *,
        turnover: Callable[[BarWindow], None] = _no_turnover,
        allocation: AllocationHook | None = None,
        point: ActingPoint | None = None,
        driver_index: int | None = None,
    ) -> None:
        """Advance every account through one decision point, in the shared order.

        The aggregate book's account opens at the first decision point an
        allocation is passed at, at the founders' notional.
        """
        if self._walk_failed:
            raise StateRefused("STATE")
        if self._native is None:
            if point is not None or driver_index is not None:
                raise StateRefused("PROFILE")
        else:
            if point is None or driver_index is None:
                raise StateRefused("CLOCK")
            if allocation is not None and not isinstance(
                allocation, FixedShareAllocation
            ):
                raise StateRefused("PROFILE")
            self._native.enter(window, point, driver_index)
        if allocation is not None and self._book is None:
            self._book = self._account(BOOK_ACCOUNT_ID)
        living = self.population.agent_ids()
        bar = self._accounts[living[0]]._priced(window)
        for agent_id in living:
            self._accounts[agent_id]._record_what_the_updates_consumed(window.as_of)
        self.step.take(
            window,
            bar,
            settle=self._settle,
            meanwhile=lambda: self._account_then_turn_over(
                bar, window, turnover, allocation
            ),
            decide=lambda: self._decide(window, allocation),
        )

    def _settle(self, as_of: UtcTimestamp, outcome: float) -> None:
        """Show every living agent what its last reading earned, at once."""
        self.population.observe(
            as_of, dict.fromkeys(self.population.agent_ids(), outcome)
        )

    def _account_then_turn_over(
        self,
        bar: Bar,
        window: BarWindow,
        turnover: Callable[[BarWindow], None],
        allocation: AllocationHook | None,
    ) -> None:
        """Account every open account for the bar, record outcomes, turn over, allocate."""
        living = self.population.agent_ids()
        finished: set[AgentId] = set()
        for agent_id in (*living, *sorted(self._closing)):
            account = self._accounts[agent_id]
            if self._native is None:
                account._account_for_the_bar(bar, window.as_of)
                complete = True
            else:
                complete = self._native.advance(
                    account, closing=agent_id in self._closing
                )
            if agent_id in self._closing and complete:
                finished.add(agent_id)
        if self._book is not None:
            if self._native is None:
                self._book._account_for_the_bar(bar, window.as_of)
            else:
                self._native.advance(self._book, closing=False)
        for agent_id in sorted(finished):
            self._closed_at[agent_id] = window.as_of
        self._closing.difference_update(finished)
        outcomes: dict[AgentId, float] = {}
        for agent_id in living:
            account = self._accounts[agent_id]
            self.population.hold(agent_id, account.held)
            if len(account.states) < 2:
                # A founder at the first decision point: nothing came before it.
                continue
            earlier, later = account.states[-2:]
            outcomes[agent_id] = later.equity / earlier.equity - 1.0
            self.population.record_outcome(agent_id, outcomes[agent_id])
        reference = None
        if self.step.previous_close is not None:
            # The reference every agent's beta is estimated against: the move
            # the instrument made over the interval this decision point's
            # outcomes span, on the prices the accounts were just marked on.
            # Once per decision point, before turnover, and none at a pass's
            # first, which has no previous close and records no outcome.
            reference = what_the_reading_earned(self.step.previous_close, bar.close)
            self.population.record_reference_return(reference)
        self._recorded = Recorded(
            as_of=window.as_of,
            outcomes=MappingProxyType(outcomes),
            reference=reference,
        )
        turnover(window)
        if allocation is not None:
            allocation.allocate(window, self.population.agent_ids())

    def _decide(self, window: BarWindow, allocation: AllocationHook | None) -> None:
        """Form every living agent's wish at once, each account's target, then the book's."""
        step = self.population.step(window, self.instrument)
        self._wishes = MappingProxyType(
            dict(zip(step.agent_ids, step.intents(), strict=True))
        )
        if self._native is not None:
            self._native.shown()
        permitted: dict[AgentId, float] = {}
        for agent_id in step.agent_ids:
            account = self._accounts[agent_id]
            if self._native is None:
                account._form_the_target_the_next_bar_acts_on(
                    window, account.states[-1]
                )
            else:
                target = account._size_target(window, account.states[-1])
                self._native.selected.factory.queue(
                    account, target, origin=self._native.learned_origin(agent_id)
                )
            # A refusal holds, so what was last permitted stands; flat before
            # anything was.
            permitted[agent_id] = (
                self._permitted.get(agent_id, FLAT)
                if account.pending is None
                else account.pending.target_exposure
            )
        self._permitted = MappingProxyType(permitted)
        if allocation is not None and self._book is not None:
            self._form_the_book(window, allocation, self._book)

    def _form_the_book(
        self, window: BarWindow, allocation: AllocationHook, book: _EvaluationAccount
    ) -> None:
        """Hold the book's target for the next bar, refusing one that is not the book's now.

        Raises:
            ValueError: If the target is not keyed by the book's identity, is in
                another instrument, or was not formed at this decision point.
        """
        target = allocation.book(window, self._permitted, book.states[-1])
        if target is not None and (
            target.agent_id != BOOK_ACCOUNT_ID
            or target.instrument != self.instrument
            or target.as_of != window.as_of
        ):
            raise ValueError(
                f"the book is sent its own target in {self.instrument!r}, formed "
                f"at {window.as_of.isoformat()}; got {target.agent_id!r}'s in "
                f"{target.instrument!r}, formed at {target.as_of.isoformat()}"
            )
        if self._native is None:
            book.pending = target
        else:
            if not isinstance(allocation, FixedShareAllocation):
                raise StateRefused("PROFILE")
            self._native.selected.factory.queue(
                book,
                target,
                origin=self._native.book_origin(allocation.weights.agent_ids),
            )

    def departure_origin(
        self, agent_id: AgentId, as_of: UtcTimestamp
    ) -> DepartureOrigin | None:
        return (
            None
            if self._native is None
            else self._native.departure_origin(agent_id, as_of)
        )

    def book_bar(self, window: BarWindow) -> AccountBar | None:
        return None if self._native is None else self._native.book_bar(window)

    def _opening(self, agent_id: AgentId) -> AccountOpening:
        return AccountOpening(
            self.member(agent_id),
            self.instrument,
            self.sizer,
            self.step,
            self.opening_equity,
            self.log,
        )

    def _account(
        self, agent_id: AgentId, *, opened_at: UtcTimestamp | None = None
    ) -> _EvaluationAccount:
        if self._native is not None:
            return self._native.selected.factory.create(
                self._opening(agent_id),
                clock=self._native.opening_clock(agent_id, opened_at=opened_at),
            )
        return _EvaluationAccount(
            agent=self.member(agent_id),
            instrument=self.instrument,
            sizer=self.sizer,
            simulator=self.simulator,
            equity=self.opening_equity,
            log=self.log,
            step=self.step,
        )


@dataclass(frozen=True)
class AllocationRecord:
    """What a fixed-share allocation did over a pass, one entry per decision point.

    Attributes:
        weights: The weights the book consumed at each decision point, over
            exactly the living after that point's turnover.
        rows: The book's ledger row at each decision point.
        recorded: What each update read: the outcomes and reference return
            the accounts recorded at that decision point.
    """

    weights: tuple[FixedShareState, ...]
    rows: tuple[BookRow, ...]
    recorded: tuple[Recorded, ...]


class FixedShareAllocation:
    """The allocation hook: the one aggregator's weights, and the book's ledger.

    Args:
        accounts: The accounts the hook is handed to, read only through
            :meth:`PopulationAccounts.recorded` and their configured
            instrument, notional and execution model's cost provenance.
        aggregator: The aggregator, at the frozen record's values.
        risk: The portfolio-risk port the netted book is handed to.
        band: The book's rebalance band, as configured.

    The weights start uniform over the founders, and the ledger opens flat at
    the accounts' notional, charging what the execution model states it
    charges. Both are frozen values, replaced at each decision point.
    """

    def __init__(
        self,
        accounts: PopulationAccounts,
        *,
        aggregator: FixedShare,
        risk: PortfolioRisk,
        band: float,
    ) -> None:
        self._accounts = accounts
        self._aggregator = aggregator
        self._risk = risk
        self.weights: FixedShareState = aggregator.start(
            accounts.population.agent_ids()
        )
        self.ledger: BookLedger = BookLedger.open(
            instrument=accounts.instrument,
            band=band,
            cost=accounts.simulator.cost_provenance(),
            opening_equity=accounts.opening_equity,
        )
        self._weights: list[FixedShareState] = []
        self._rows: list[BookRow] = []
        self._read: list[Recorded] = []

    def snapshot(self) -> AllocationSnapshot:
        """Capture weights, both ledger lags and all output histories without advancing."""
        return AllocationSnapshot(
            self.weights,
            self.ledger.detached(),
            tuple(self._weights),
            tuple(self._rows),
            tuple(_detached_recorded(record) for record in self._read),
        )

    @classmethod
    def restored(
        cls,
        saved: AllocationSnapshot,
        *,
        accounts: PopulationAccounts,
        aggregator: FixedShare,
        risk: PortfolioRisk,
        band: float,
    ) -> FixedShareAllocation:
        """Validate against the rebound account/cost/band before returning a candidate."""
        initial_weights = aggregator.start(accounts.population.agent_ids())
        initial_ledger = BookLedger.open(
            instrument=accounts.instrument,
            band=band,
            cost=accounts.simulator.cost_provenance(),
            opening_equity=accounts.opening_equity,
        )
        ledger = saved.ledger.detached()
        if (
            ledger.instrument != accounts.instrument
            or ledger.band != band
            or ledger.cost_scenario_id != initial_ledger.cost_scenario_id
            or ledger.one_side_rate != initial_ledger.one_side_rate
            or saved.weights.agent_ids != tuple(sorted(accounts.population.agent_ids()))
        ):
            raise StateRefused("STATE")

        def detached_weight(value: FixedShareState) -> FixedShareState:
            return FixedShareState(
                value.agent_ids, value.weights, value.count, value.sum_of_squares
            )

        cls._validate_history(saved, accounts, initial_ledger, initial_weights)
        candidate = cls.__new__(cls)
        candidate._accounts = accounts
        candidate._aggregator = aggregator
        candidate._risk = risk
        candidate.weights = detached_weight(saved.weights)
        candidate.ledger = ledger
        candidate._weights = [detached_weight(value) for value in saved.weight_history]
        candidate._rows = list(saved.row_history)
        candidate._read = [
            _detached_recorded(record) for record in saved.recorded_history
        ]
        return candidate

    @staticmethod
    def _validate_history(
        saved: AllocationSnapshot,
        accounts: PopulationAccounts,
        initial_ledger: BookLedger,
        initial_weights: FixedShareState,
    ) -> None:
        """Check completed-decision correspondence without replaying accounting."""
        count = len(saved.weight_history)
        if count != len(saved.row_history) or count != len(saved.recorded_history):
            raise StateRefused("STATE")
        if not count:
            if (
                saved.ledger != initial_ledger
                or not _same_weights(saved.weights, initial_weights)
                or accounts._book is not None
            ):
                raise StateRefused("STATE")
            return
        book = accounts._book
        if book is None or len(book.states) != count:
            raise StateRefused("OWNER")
        previous = None
        for weight, row, record, state in zip(
            saved.weight_history,
            saved.row_history,
            saved.recorded_history,
            book.states,
            strict=True,
        ):
            if (
                row.as_of != record.as_of
                or row.as_of != state.as_of
                or not within_clock(row.as_of, accounts.step.previous_as_of)
                or (previous is not None and row.as_of <= previous)
            ):
                raise StateRefused("CLOCK")
            if (
                row.decision.agent_ids != weight.agent_ids
                or len(row.decision.shares) != len(weight.agent_ids)
                or row.decision.constrained.instrument != accounts.instrument
                or row.decision.constrained.as_of != row.as_of
                or row.decision.held != state.exposures.get(accounts.instrument)
                or not set(record.outcomes) <= set(accounts._accounts)
            ):
                raise StateRefused("STATE")
            previous = row.as_of
        latest = saved.row_history[-1]
        ledger = saved.ledger
        if (
            not _same_weights(saved.weights, saved.weight_history[-1])
            or saved.recorded_history[-1] != accounts.recorded()
            or (ledger.equity, ledger.held, ledger.costs_charged)
            != (book.equity, book.held, book.charged)
            or ledger.close != accounts.step.previous_close
            or latest.as_of != accounts.step.previous_as_of
            or book.pending != latest.decision.target
        ):
            raise StateRefused("STATE")

        def lag_matches(decided, row: BookRow) -> bool:
            return (
                decided.agent_ids,
                decided.shares,
                decided.netted,
                decided.constrained,
                decided.sent,
            ) == (
                row.decision.agent_ids,
                row.decision.shares,
                row.decision.netted,
                row.decision.constrained.target,
                row.decision.sent,
            )

        if not lag_matches(ledger._last, latest):
            raise StateRefused("STATE")
        if (count == 1 and ledger._before != initial_ledger._last) or (
            count > 1 and not lag_matches(ledger._before, saved.row_history[-2])
        ):
            raise StateRefused("STATE")

    def allocate(self, window: BarWindow, living: tuple[AgentId, ...]) -> None:
        """Update the weights over exactly ``living``, from what this point recorded.

        Raises:
            ValueError: If what the accounts recorded is not this decision
                point's.
        """
        recorded = self._accounts.recorded()
        if recorded.as_of != window.as_of:
            raise ValueError(
                f"the update at {window.as_of.isoformat()} reads what the accounts "
                "recorded there, but they last recorded at "
                f"{'nothing' if recorded.as_of is None else recorded.as_of.isoformat()}"
            )
        outcomes = recorded.outcomes
        ids = np.asarray(living, dtype=np.str_)
        has = np.isin(ids, np.asarray(tuple(outcomes), dtype=np.str_))
        # An agent with no outcome is asleep; its slot is never read.
        returns = np.full(ids.size, np.nan)
        returns[has] = [outcomes[agent_id] for agent_id in ids[has].tolist()]
        self.weights = self._aggregator.update(
            self.weights,
            living=living,
            returns=returns,
            recorded=has,
            reference=recorded.reference,
        )
        self._weights.append(self.weights)
        self._read.append(recorded)
        self._accounts.log.record(
            "decision_point_shown", bar_ts=window.as_of, stage="allocate"
        )

    def book(
        self,
        window: BarWindow,
        permitted: Mapping[AgentId, float],
        account: AccountState,
    ) -> PositionTarget | None:
        """Net, bound and band the book from this point's weights.

        Raises:
            ValueError: If ``permitted`` is not keyed by exactly the agents the
                weights were updated over.
        """
        weights = self.weights
        if set(permitted) != set(weights.agent_ids):
            raise ValueError(
                "the book is netted over exactly the agents weighted at "
                f"{window.as_of.isoformat()}; permitted names "
                f"{sorted(set(permitted) ^ set(weights.agent_ids))} besides"
            )
        self.ledger, row = self.ledger.decide(
            bar=window.bars[self._accounts.instrument],
            account=account,
            agent_ids=weights.agent_ids,
            weights=weights.weights,
            permitted=np.fromiter(
                (permitted[agent_id] for agent_id in weights.agent_ids),
                dtype=np.float64,
                count=len(weights.agent_ids),
            ),
            risk=self._risk,
            account_bar=self._accounts.book_bar(window),
        )
        self._rows.append(row)
        self._accounts.log.record(
            "intent_sized",
            bar_ts=window.as_of,
            stage="allocate",
            agent_id=BOOK_ACCOUNT_ID,
        )
        return row.decision.target

    def record(self) -> AllocationRecord:
        """Everything the allocation did so far, one entry per decision point."""
        return AllocationRecord(
            weights=tuple(self._weights),
            rows=tuple(self._rows),
            recorded=tuple(self._read),
        )
