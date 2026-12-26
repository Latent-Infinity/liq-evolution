"""Native construction and rebinding from independently admitted immutable models."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, replace
from decimal import Decimal
from types import MappingProxyType
from typing import assert_never

from liq.evolution.ecology.account_factory import (
    AccountBar,
    AccountClock,
    AccountOpening,
)
from liq.evolution.ecology.account_origin import (
    ActingPoint,
    DepartureOrigin,
    TargetOrigin,
)
from liq.evolution.ecology.account_state import _EvaluationAccount
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID, PositionTarget
from liq.sim.config import ProviderConfig, SimulatorConfig
from liq.sim.config_serialization import (
    _configuration_json as _shared_configuration_json,
)
from liq.sim.config_serialization import (
    _ConfigurationShapeRefused,
)
from liq.sim.continuation import (
    ContinuationContext,
    ContinuationError,
    ExecutionProfile,
)
from liq.sim.continuation_work import ContinuationWork
from liq.sim.simulator import Simulator

from .liq_sim import LiqSimExecutionAdapter
from .native_account import NativeEcologyAccount
from .native_account_bindings import NativeAccountBindings
from .native_account_codec import decode_native_state
from .native_account_evidence import book_execution
from .native_account_restore import _require_restore_inputs
from .native_account_state import NativeEcologyAccountState, profile_of


def _configuration_json(model: ProviderConfig | SimulatorConfig) -> str:
    """Preserve the factory's deliberate fixed-source refusal category."""
    try:
        return _shared_configuration_json(model)
    except _ConfigurationShapeRefused as error:
        if type(error) is not _ConfigurationShapeRefused:
            raise
        raise StateRefused("STATE") from None


def _native(account: _EvaluationAccount) -> NativeEcologyAccount:
    match account:
        case NativeEcologyAccount() as native:
            return native
        case _EvaluationAccount():
            raise StateRefused("PROFILE")
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True, repr=False)
class NativeAccountFactory:
    """Use actual named-cost configuration and a real admitted context, without a side ledger."""

    presentation: LiqSimExecutionAdapter
    context: ContinuationContext
    simulator_config: InitVar[SimulatorConfig]
    fx_rates: Mapping[str, Decimal]
    work: ContinuationWork | None = field(default=None, repr=False, compare=False)
    _provider_json: str = field(init=False)
    _simulator_json: str = field(init=False)
    _initial_capital: Decimal = field(init=False)

    def __post_init__(self, simulator_config: SimulatorConfig) -> None:
        provider = self.presentation.resolved_provider_config()
        provider.borrow_rate_annual = Decimal(0)
        supplied = self.context
        try:
            admitted = ContinuationContext.for_configuration(
                provider,
                simulator_config,
                run_id=supplied.run_id,
                owner_id=supplied.owner_id,
                config_hash=supplied.config_hash,
                source_hash=supplied.source_hash,
                cost_scenario_id=supplied.cost_scenario_id,
                dependency_versions=supplied.dependency_versions,
                input_bindings=supplied.input_bindings,
                min_order_delay_bars=supplied.min_order_delay_bars,
                execution_profile=supplied.execution_profile,
                instrument=supplied.instrument,
                maximum_position_exposure=supplied.maximum_position_exposure,
            )
            supplied.validate_rates(fx_rates=dict(self.fx_rates), swap_rates=None)
        except _ConfigurationShapeRefused as error:
            if type(error) is not _ConfigurationShapeRefused:
                raise
            raise StateRefused("STATE") from None
        except ContinuationError:
            raise StateRefused("PROVENANCE") from None
        if (
            admitted != supplied
            or supplied.execution_profile != ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE
            or supplied.cost_scenario_id != self.presentation.cost_scenario_id
            or supplied.maximum_position_exposure
            != Decimal(str(self.presentation.maximum_position_exposure))
            or supplied.min_order_delay_bars != self.presentation.minimum_delay_bars
            or simulator_config.min_order_delay_bars != supplied.min_order_delay_bars
            or simulator_config.initial_capital <= 0
            or simulator_config.funding.enabled
            or provider.pdt_enabled
            or provider.account_currency != "USD"
        ):
            raise StateRefused("PROVENANCE")
        object.__setattr__(self, "fx_rates", MappingProxyType(dict(self.fx_rates)))
        object.__setattr__(self, "_provider_json", _configuration_json(provider))
        object.__setattr__(
            self, "_simulator_json", _configuration_json(simulator_config)
        )
        object.__setattr__(self, "_initial_capital", simulator_config.initial_capital)

    def _preflight(
        self, opening: AccountOpening, clock: AccountClock
    ) -> NativeAccountBindings:
        try:
            expected = replace(self.context, owner_id=opening.agent.agent_id)
        except ContinuationError:
            raise StateRefused("PROVENANCE") from None
        if (
            type(opening.opening_equity) not in (int, float)
            or not math.isfinite(opening.opening_equity)
            or opening.opening_equity <= 0
            or opening.instrument != expected.instrument
            or Decimal(str(opening.opening_equity)) != self._initial_capital
        ):
            raise StateRefused("PROVENANCE")
        return NativeAccountBindings(
            1,
            profile_of(expected),
            expected.run_id,
            opening.agent.agent_id,
            opening.instrument,
            expected,
            opening,
            self.presentation,
            clock,
            self.fx_rates,
        )

    def _admit(self, account: _EvaluationAccount) -> NativeEcologyAccount:
        native = _native(account)
        if (
            self.work is not None
            and vars(native._session).get("_work") is not self.work
        ):
            raise StateRefused("PROVENANCE")
        bound = native.bindings
        expected = replace(self.context, owner_id=native.agent.agent_id)
        opening = bound.opening
        if (
            type(bound.schema_version) is not int
            or bound.schema_version != 1
            or bound.profile != profile_of(bound.context)
            or bound.context != expected
            or (bound.run_id, bound.owner_id, bound.instrument)
            != (expected.run_id, expected.owner_id, expected.instrument)
            or bound.cost_presentation is not self.presentation
            or native.simulator is not self.presentation
            or dict(bound.fx_rates) != dict(self.fx_rates)
            or opening.agent is not native.agent
            or opening.sizer is not native.sizer
            or opening.step is not native.step
            or opening.log is not native.log
            or opening.instrument != native.instrument
            or Decimal(str(opening.opening_equity)) != self._initial_capital
        ):
            raise StateRefused("PROVENANCE")
        return native

    def create(
        self, opening: AccountOpening, *, clock: AccountClock
    ) -> NativeEcologyAccount:
        bindings = self._preflight(opening, clock)
        provider = ProviderConfig.model_validate_json(self._provider_json, strict=True)
        config = SimulatorConfig.model_validate_json(self._simulator_json, strict=True)
        ambient = random.getstate()
        try:
            fresh = Simulator(provider_config=provider, config=config)
        finally:
            random.setstate(ambient)
        fresh.participation = self.context.participation
        return NativeEcologyAccount.begin(
            bindings,
            fresh_simulator=fresh,
            **({} if self.work is None else {"work": self.work}),
        )

    def restore(
        self, saved: AccountSnapshot, *, opening: AccountOpening, clock: AccountClock
    ) -> NativeEcologyAccount:
        bindings = self._preflight(opening, clock)
        if saved.native_fragment is None:
            raise StateRefused("PROFILE")
        held = decode_native_state(saved.native_fragment)
        return self._restore_decoded(saved, held, opening=opening, bindings=bindings)

    def restore_decoded(
        self,
        saved: AccountSnapshot,
        held: object,
        *,
        opening: AccountOpening,
        clock: AccountClock,
    ) -> NativeEcologyAccount:
        """Consume an already borrowed native state through the original factory suffix."""
        bindings = self._preflight(opening, clock)
        if saved.native_fragment is None or type(held) is not NativeEcologyAccountState:
            raise StateRefused("PROFILE")
        return self._restore_decoded(saved, held, opening=opening, bindings=bindings)

    def _restore_decoded(
        self,
        saved: AccountSnapshot,
        held: NativeEcologyAccountState,
        *,
        opening: AccountOpening,
        bindings: NativeAccountBindings,
    ) -> NativeEcologyAccount:
        """Keep factory provenance and actual-port admission for a decoded state."""
        checkpoint = held.native.native_checkpoint
        if (
            _configuration_json(checkpoint.provider_config),
            _configuration_json(checkpoint.simulator_config),
        ) != (self._provider_json, self._simulator_json):
            raise StateRefused("PROVENANCE")
        _require_restore_inputs(
            saved,
            bindings,
            agent=opening.agent,
            sizer=opening.sizer,
            simulator=self.presentation,
            step=opening.step,
            log=opening.log,
        )
        return NativeEcologyAccount._restored(
            saved, held, bindings, **({} if self.work is None else {"work": self.work})
        )

    def advance(
        self, account: _EvaluationAccount, point: ActingPoint, *, closing: bool
    ) -> AccountBar:
        native = self._admit(account)
        if closing != native.is_closing:
            raise StateRefused("STATE")
        result = native.advance(point)
        evidence = None
        if account.agent.agent_id == BOOK_ACCOUNT_ID:
            evidence = book_execution(
                point,
                result,
                source_hash=self.context.source_hash,
                mapping_identity=dict(self.context.input_bindings)[
                    "ecology_native_mapping"
                ],
                fx_rates=self.fx_rates,
            )
        return AccountBar(result.observation, result.lifecycle_complete, evidence)

    def queue(
        self,
        account: _EvaluationAccount,
        target: PositionTarget | None,
        *,
        origin: TargetOrigin,
    ) -> None:
        self._admit(account).queue_target(target, origin=origin)

    def depart(self, account: _EvaluationAccount, *, origin: DepartureOrigin) -> None:
        self._admit(account).close(origin.as_of, origin=origin)
