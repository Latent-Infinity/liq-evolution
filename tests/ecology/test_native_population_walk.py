"""A population walked through real native accounts, and the refusals around it.

Nothing here is market data: the walks are over the declared arithmetic stream
S1 in ``tests/support/turnover_stream.py``, priced as declared constant-step bars.
Every figure is about that stream and none says anything about an instrument.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, cast

import pytest

from liq.evolution.ecology import adapters
from liq.evolution.ecology.account_factory import AccountClock, NativeAccounts
from liq.evolution.ecology.account_origin import (
    ActingPoint,
    DepartureOrigin,
    WholeParent,
)
from liq.evolution.ecology.adapters.native_account_factory import NativeAccountFactory
from liq.evolution.ecology.agent import PopulationState
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.config import EcologyConfig
from liq.evolution.ecology.driver import WalkCursor
from liq.evolution.ecology.population_accounts import (
    FixedShareAllocation,
    PopulationAccounts,
    PopulationEvaluation,
)
from liq.evolution.ecology.types import BarWindow
from liq.sim.config import SimulatorConfig
from liq.sim.continuation import ContinuationContext, ExecutionProfile
from tests.ecology.test_liq_sim_adapter import adapter
from tests.ecology.test_population_accounts import (
    BAND,
    NEWBORN,
    _frozen_aggregator,
    _population,
)
from tests.support import turnover_stream as streams

IDENTITY = hashlib.sha256(b"declared-native-walk").hexdigest()
COUNT = 12
TURNOVER_AT = 6
OPENING = 1000.0
CONFIG = EcologyConfig(run_id="native-walk")


@dataclass
class Walk:
    """One native population owner, its selection and its allocation."""

    state: PopulationState
    accounts: PopulationAccounts
    selected: NativeAccounts
    allocation: FixedShareAllocation
    windows: tuple[BarWindow, ...]

    def run(
        self, *, turnover: Callable[[BarWindow], None] | None = None
    ) -> PopulationEvaluation:
        if turnover is None:
            return self.accounts.run(
                self.selected.source, CONFIG, allocation=self.allocation
            )
        return self.accounts.run(
            self.selected.source,
            CONFIG,
            allocation=self.allocation,
            turnover=turnover,
        )


def _walk(*, count: int = COUNT) -> Walk:
    windows = streams.priced(count=count)
    presentation = adapter()
    provider = presentation.resolved_provider_config()
    provider.borrow_rate_annual = Decimal(0)
    simulator = SimulatorConfig(
        initial_capital=Decimal(str(OPENING)),
        max_position_pct=presentation.maximum_position_exposure,
    )
    context = ContinuationContext.for_configuration(
        provider,
        simulator,
        run_id=CONFIG.run_id,
        owner_id="declared",
        config_hash=IDENTITY,
        source_hash=IDENTITY,
        cost_scenario_id=presentation.cost_scenario_id,
        dependency_versions=(("liq-sim", importlib.metadata.version("liq-sim")),),
        input_bindings=(("ecology_native_mapping", IDENTITY),),
        execution_profile=ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        instrument=streams.INSTRUMENT,
        maximum_position_exposure=Decimal(str(presentation.maximum_position_exposure)),
    )
    state = _population()
    source = streams.Watched(windows, state)
    first = windows[0].bars[streams.INSTRUMENT]

    def point_for(window: BarWindow, index: int) -> ActingPoint:
        following = windows[index + 1] if index + 1 < len(windows) else None
        return ActingPoint(
            window.bars[streams.INSTRUMENT],
            index,
            index,
            None
            if following is None
            else following.bars[streams.INSTRUMENT].period_start,
            None if following is None else following.as_of,
            following is None,
            IDENTITY,
            {},
            WholeParent(),
        )

    selected = NativeAccounts(
        state,
        NativeAccountFactory(presentation, context, simulator, {}),
        AccountClock(0, first.period_start, None, None, IDENTITY, False),
        source,
        WalkCursor.start(CONFIG),
        point_for,
    )
    accounts = PopulationAccounts(
        state,
        instrument=streams.INSTRUMENT,
        sizer=adapters.NullRiskSizer(),
        simulator=presentation,
        opening_equity=OPENING,
        native=selected,
    )
    allocation = FixedShareAllocation(
        accounts,
        aggregator=_frozen_aggregator(),
        risk=adapters.NullPortfolioRisk(),
        band=BAND,
    )
    return Walk(state, accounts, selected, allocation, windows)


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def _turnover(walk: Walk) -> Callable[[BarWindow], None]:
    """At one point the holder dies and a newborn is admitted, as the steady state does."""
    seen = {"index": -1}

    def hook(window: BarWindow) -> None:
        seen["index"] += 1
        if seen["index"] != TURNOVER_AT:
            return
        state, accounts = walk.state, walk.accounts
        dead = max(state.agent_ids(), key=state.realised)
        origin = accounts.departure_origin(dead, window.as_of)
        state.cull(dead, died_at=window.as_of)
        accounts.close(dead, as_of=window.as_of, origin=origin)
        state.admit(
            replace(
                streams.founder(7),
                agent_id=NEWBORN,
                parents=(dead,),
                born_at=window.as_of,
            )
        )
        accounts.open(NEWBORN, as_of=window.as_of)

    return hook


def test_a_native_walk_accounts_every_member_and_keeps_the_book() -> None:
    walk = _walk()
    result = walk.run()
    assert len(result.accounts) == 3
    for states in (account.states for account in result.accounts.values()):
        assert [s.as_of for s in states] == [w.as_of for w in walk.windows]
    book = result.book
    assert book is not None
    assert len(book.states) == COUNT
    assert book.fills, "the book trades the declared stream"
    assert any(account.fills for account in result.accounts.values())


def test_a_native_walk_opens_a_birth_and_closes_a_death_through_the_factory() -> None:
    walk = _walk()
    result = walk.run(turnover=_turnover(walk))
    assert NEWBORN in result.accounts
    assert len(result.closed_at) == 1
    (dead,) = result.closed_at
    assert result.opened_at[NEWBORN] == walk.windows[TURNOVER_AT].as_of
    assert result.accounts[NEWBORN].states[0].as_of == walk.windows[TURNOVER_AT].as_of
    assert result.accounts[dead].states[-1].as_of == result.closed_at[dead]


def test_a_native_visit_needs_its_point_and_a_fixed_share_allocation() -> None:
    walk = _walk()
    window = walk.windows[0]
    with _refused("CLOCK"):
        walk.accounts.visit(window)
    point = walk.selected.point_for(window, 0)
    with _refused("CLOCK"):
        walk.accounts.visit(window, point=point)
    with _refused("PROFILE"):
        walk.accounts.visit(
            window,
            point=point,
            driver_index=0,
            allocation=cast("Any", _NotFixedShare()),
        )


class _NotFixedShare:
    """An allocation hook that is not the one native books admit."""

    def allocate(self, window: BarWindow, living: tuple[str, ...]) -> None:
        raise AssertionError("never reached")


def test_a_normalized_visit_refuses_native_handoffs() -> None:
    state = _population()
    accounts = PopulationAccounts(
        state,
        instrument=streams.INSTRUMENT,
        sizer=adapters.NullRiskSizer(),
        simulator=adapter(),
        opening_equity=OPENING,
    )
    window = streams.priced(count=2)[0]
    with _refused("PROFILE"):
        accounts.visit(window, driver_index=0)
    with _refused("PROFILE"):
        accounts.run(
            streams.Watched((window,), state),
            CONFIG,
            point_for=cast("Any", lambda w, i: None),
        )
    state.cull("founder-000", died_at=window.as_of)
    origin = DepartureOrigin(0, window.as_of, 1, 0, "founder-000", 0)
    with _refused("PROFILE"):
        accounts.close("founder-000", as_of=window.as_of, origin=origin)


def test_closing_a_native_account_needs_the_departure_origin_at_that_instant() -> None:
    walk = _walk()
    window = walk.windows[0]
    walk.state.cull("founder-000", died_at=window.as_of)
    with _refused("PROVENANCE"):
        walk.accounts.close("founder-000", as_of=window.as_of)


@pytest.mark.parametrize(
    "change",
    [
        {"initial_native_index": 1},
        {"opened_as_of": "stamp", "opening_decision_index": 0},
        {"opening_decision_index": 0},
    ],
    ids=["native index", "opened stamp", "decision index"],
)
def test_native_selection_must_start_from_the_untouched_first_clock(
    change: dict[str, object],
) -> None:
    walk = _walk()
    clock = walk.selected.first_clock
    if change.get("opened_as_of") == "stamp":
        change = {**change, "opened_as_of": clock.first_period_start}
    with _refused("CLOCK"):
        PopulationAccounts(
            walk.state,
            instrument=streams.INSTRUMENT,
            sizer=adapters.NullRiskSizer(),
            simulator=walk.selected.factory.presentation,
            opening_equity=OPENING,
            native=replace(walk.selected, first_clock=replace(clock, **change)),
        )


def test_a_native_run_of_the_selection_walks_through_its_own_point_provider() -> None:
    walk = _walk(count=3)
    result = walk.accounts.run(
        walk.selected.source,
        CONFIG,
        allocation=walk.allocation,
        cursor=walk.selected.cursor,
        point_for=walk.selected.point_for,
    )
    assert result.book is not None
