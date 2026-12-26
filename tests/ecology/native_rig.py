"""A real native account driven over declared constant-price bars.

Nothing here is market data and nothing here may be read as market data. The
bars are declared flat or stepped placeholders whose only job is to carry a
period and a price to the actual native execution session, so that the order,
fill, valuation and snapshot machinery runs for real. Every number a test
computes from this rig is a number about the rig, never about any instrument.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import random
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, overload

from liq.evolution.ecology import adapters
from liq.evolution.ecology.account_factory import AccountClock
from liq.evolution.ecology.account_origin import (
    ActingPoint,
    BookOrigin,
    DepartureOrigin,
    FirstHalf,
    LearnedOrigin,
    RemainingHalf,
    WholeParent,
)
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters.native_account import NativeEcologyAccount
from liq.evolution.ecology.adapters.native_account_state import NativeAccountAdvance
from liq.evolution.ecology.population_accounts import PopulationAccounts
from liq.evolution.ecology.step import DecisionStep
from liq.evolution.ecology.types import (
    BOOK_ACCOUNT_ID,
    Bar,
    BarWindow,
    Intent,
    PositionTarget,
)
from liq.sim.config import ParticipationConfig, SimulatorConfig
from liq.sim.continuation import ContinuationContext, ExecutionProfile
from liq.sim.simulator import Simulator
from tests.ecology.test_checkpoint_state import _founded
from tests.ecology.test_liq_sim_adapter import adapter

INSTRUMENT = "SYM"
START = datetime(2026, 1, 1, tzinfo=UTC)
IDENTITY = hashlib.sha256(b"declared-rig-binding").hexdigest()

type Admission = WholeParent | FirstHalf | RemainingHalf


@dataclass(frozen=True, slots=True)
class _BookFormer:
    """The aggregate book's identity, forming no wish of its own."""

    agent_id: str = BOOK_ACCOUNT_ID

    def intend(self, window: BarWindow, instrument: str) -> Intent:
        raise AssertionError("the rig never asks the book to intend")

    def observe(self, as_of: datetime, outcome: float) -> object:
        return None


class Rig:
    """One native owner plus the declared clock that drives it bar by bar."""

    def __init__(
        self,
        *,
        book: bool = False,
        equity: float = 1000.0,
        participation: ParticipationConfig | None = None,
    ) -> None:
        accounts = PopulationAccounts(
            _founded(),
            instrument=INSTRUMENT,
            sizer=adapters.NullRiskSizer(),
            simulator=adapters.NullExecutionSimulator(),
            opening_equity=equity,
        )
        presentation = adapter()
        provider = presentation.resolved_provider_config()
        provider.borrow_rate_annual = Decimal(0)
        ambient = random.getstate()
        try:
            simulator = Simulator(
                provider_config=provider,
                config=SimulatorConfig(
                    initial_capital=Decimal(str(equity)),
                    max_position_pct=presentation.maximum_position_exposure,
                ),
            )
        finally:
            random.setstate(ambient)
        simulator.participation = participation
        agent = (
            _BookFormer()
            if book
            else accounts.member(accounts.population.agent_ids()[0])
        )
        self.owner = agent.agent_id
        context = ContinuationContext.for_simulator(
            simulator,
            run_id="declared-rig",
            owner_id=self.owner,
            config_hash=IDENTITY,
            source_hash=IDENTITY,
            cost_scenario_id=presentation.cost_scenario_id,
            dependency_versions=(("liq-sim", importlib.metadata.version("liq-sim")),),
            input_bindings=(("ecology_native_mapping", IDENTITY),),
            execution_profile=ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
            instrument=INSTRUMENT,
            maximum_position_exposure=Decimal(
                str(presentation.maximum_position_exposure)
            ),
        )
        self.bindings = native.NativeAccountBindings(
            1,
            "native_fifo_ecology_venue"
            if participation is None
            else "native_fifo_ecology_venue_participation_v1",
            "declared-rig",
            self.owner,
            INSTRUMENT,
            context,
            native.AccountOpening(
                agent,
                INSTRUMENT,
                accounts.sizer,
                DecisionStep(),
                accounts.opening_equity,
            ),
            presentation,
            AccountClock(0, START, None, 0 if book else None, IDENTITY, False),
            {},
        )
        self.simulator = simulator
        self.account = NativeEcologyAccount.begin(
            self.bindings, fresh_simulator=simulator
        )

    def bar(self, index: int, price: float = 100.0) -> Bar:
        start = START + timedelta(minutes=index)
        end = start + timedelta(minutes=1)
        return Bar(INSTRUMENT, start, end, price, price, price, price, 1000.0)

    def point(
        self,
        index: int,
        price: float = 100.0,
        admission: Admission | None = None,
        **changes: object,
    ) -> ActingPoint:
        bar = self.bar(index, price)
        base = ActingPoint(
            bar,
            index,
            index,
            bar.period_end,
            bar.period_end + timedelta(minutes=1),
            False,
            IDENTITY,
            {},
            admission or WholeParent(),
        )
        return replace(base, **changes)

    def go(
        self, index: int, price: float = 100.0, admission: Admission | None = None
    ) -> NativeAccountAdvance:
        """Take one decision point through the shared step, as the walk does."""
        point = self.point(index, price, admission)
        window = BarWindow(
            as_of=point.bar.period_end,
            segment_id="declared",
            segment_role="train",
            bars=MappingProxyType({INSTRUMENT: point.bar}),
            features=MappingProxyType({}),
            feature_schema_version="declared-1",
        )
        advanced: list[NativeAccountAdvance] = []
        self.bindings.opening.step.take(
            window,
            point.bar,
            settle=lambda *_: None,
            meanwhile=lambda: advanced.append(self.account.advance(point)),
            decide=lambda: None,
        )
        return advanced[0]

    @overload
    def origin(self, index: int, kind: Literal["learned"] = ...) -> LearnedOrigin: ...

    @overload
    def origin(self, index: int, kind: Literal["book"]) -> BookOrigin: ...

    @overload
    def origin(self, index: int, kind: Literal["departure"]) -> DepartureOrigin: ...

    def origin(
        self, index: int, kind: Literal["learned", "book", "departure"] = "learned"
    ) -> LearnedOrigin | BookOrigin | DepartureOrigin:
        """The origin of the reading formed at decision point ``index``."""
        as_of = START + timedelta(minutes=index + 1)
        match kind:
            case "learned":
                return LearnedOrigin(index, as_of, index + 1, index, self.owner, 3)
            case "book":
                return BookOrigin(
                    index, as_of, index + 1, index, BOOK_ACCOUNT_ID, (("member", 3),)
                )
            case "departure":
                return DepartureOrigin(index, as_of, index + 1, index, self.owner, 3)

    def target(self, index: int, exposure: float) -> PositionTarget:
        return PositionTarget(
            self.owner, INSTRUMENT, exposure, START + timedelta(minutes=index + 1)
        )

    def queue(
        self,
        index: int,
        exposure: float,
        kind: Literal["learned", "book"] = "learned",
    ) -> None:
        self.account.queue_target(
            self.target(index, exposure), origin=self.origin(index, kind)
        )
