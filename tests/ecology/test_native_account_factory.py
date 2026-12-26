"""Unpriced native factory admission, constructor and immutable binding contracts."""

import importlib
import importlib.util
import random
from dataclasses import replace
from types import ModuleType
from typing import Literal, assert_never

import pytest

from liq.evolution.ecology.account_origin import DepartureOrigin, LearnedOrigin
from liq.evolution.ecology.adapters.liq_sim import LiqSimExecutionAdapter
from liq.evolution.ecology.adapters.native_account import NativeEcologyAccount
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID
from liq.sim.config import ProviderConfig, SimulatorConfig
from liq.sim.simulator import Simulator
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_native_account_metadata import _fresh_native_input


def _api() -> ModuleType:
    name = "liq.evolution.ecology.adapters.native_account_factory"
    assert importlib.util.find_spec(name) is not None, (
        "native accounts need the concrete creation/rebinding factory"
    )
    return importlib.import_module(name)


def test_unpriced_factory_create_restore_uses_same_ports_models_and_preserves_ambient_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual existing unpriced model/context inputs, no market records.
    api = _api()
    binding, supplied = _fresh_native_input()
    factory = api.NativeAccountFactory(
        binding.cost_presentation, binding.context, supplied.config, binding.fx_rates
    )
    before = random.getstate()
    owner = factory.create(binding.opening, clock=binding.opening_clock)
    assert random.getstate() == before
    saved = owner.snapshot()

    def fresh(*, provider_config: ProviderConfig, config: SimulatorConfig) -> Simulator:
        raise AssertionError("restore entered a fresh Simulator constructor")

    monkeypatch.setattr(api, "Simulator", fresh)
    restored = factory.restore(
        saved, opening=binding.opening, clock=binding.opening_clock
    )
    assert restored.snapshot() == saved
    assert restored.bindings.opening is binding.opening
    assert restored.simulator is binding.cost_presentation
    assert restored.step is binding.opening.step
    assert random.getstate() == before


@pytest.mark.parametrize(
    "damage", ["missing_clock", "mapping", "book_role", "capital", "instrument"]
)
def test_factory_refuses_invalid_construction_inputs_before_simulator_entry(
    damage: Literal["missing_clock", "mapping", "book_role", "capital", "instrument"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the original actual unpriced configuration and a constructor trap.
    api = _api()
    binding, supplied = _fresh_native_input()
    factory = api.NativeAccountFactory(
        binding.cost_presentation, binding.context, supplied.config, binding.fx_rates
    )
    calls: list[str] = []

    def fresh(*, provider_config: ProviderConfig, config: SimulatorConfig) -> Simulator:
        calls.append("fresh")
        raise AssertionError("invalid metadata reached Simulator")

    monkeypatch.setattr(api, "Simulator", fresh)
    opening, clock = binding.opening, binding.opening_clock
    match damage:
        case "missing_clock":
            clock = None
        case "mapping":
            clock = replace(clock, mapping_identity="different-mapping")
        case "book_role":
            opening = replace(opening, agent=_accounts().member(BOOK_ACCOUNT_ID))
        case "capital":
            opening = replace(opening, opening_equity=0.0)
        case "instrument":
            opening = replace(opening, instrument="different-instrument")
        case unreachable:
            assert_never(unreachable)
    # When/Then: malformed pure metadata refuses before construction or process RNG change.
    before = random.getstate()
    with pytest.raises(StateRefused):
        factory.create(opening, clock=clock)
    assert calls == []
    assert random.getstate() == before


@pytest.mark.parametrize(
    "value", [(1, 2), float("nan"), float("inf")], ids=["tuple", "nan", "inf"]
)
def test_factory_admits_original_metadata_before_any_json_normalization(
    value: tuple[int, ...] | float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: only an unsupported Any-valued fee metadata fault, never a new cost scenario/run.
    api = _api()
    binding, supplied = _fresh_native_input()
    provider = binding.cost_presentation.resolved_provider_config()
    provider.fee_params["unsupported-metadata"] = value

    def configured(self: LiqSimExecutionAdapter) -> ProviderConfig:
        return provider.model_copy(deep=True)

    def fresh(*, provider_config: ProviderConfig, config: SimulatorConfig) -> Simulator:
        raise AssertionError("unsupported original model metadata reached Simulator")

    monkeypatch.setattr(LiqSimExecutionAdapter, "resolved_provider_config", configured)
    monkeypatch.setattr(api, "Simulator", fresh)
    # When: original tuple/nonfinite input is presented before JSON can turn it into list/null.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        api.NativeAccountFactory(
            binding.cost_presentation,
            binding.context,
            supplied.config,
            binding.fx_rates,
        )


@pytest.mark.parametrize("operation", ["queue", "depart"])
def test_another_factory_cannot_command_the_actual_owner_before_binding_admission(
    operation: Literal["queue", "depart"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one genuine unpriced owner and a different immutable source identity.
    api = _api()
    binding, supplied = _fresh_native_input()
    factory = api.NativeAccountFactory(
        binding.cost_presentation, binding.context, supplied.config, binding.fx_rates
    )
    owner = factory.create(binding.opening, clock=binding.opening_clock)
    saved = owner.snapshot()
    other = api.NativeAccountFactory(
        binding.cost_presentation,
        replace(binding.context, source_hash="0" * 64),
        supplied.config,
        binding.fx_rates,
    )
    calls: list[str] = []

    def ready(self: NativeEcologyAccount) -> None:
        calls.append("local-entry")
        raise AssertionError("foreign factory reached native command/snapshot entry")

    stamp = binding.first_period_start
    assert stamp is not None
    learned = LearnedOrigin(0, stamp, 1, 0, binding.owner_id, 0)
    departed = DepartureOrigin(0, stamp, 1, 0, binding.owner_id, 0)
    # When: each foreign-factory command crosses the same actual association gate.
    with monkeypatch.context() as local:
        local.setattr(NativeEcologyAccount, "_ready", ready)
        with pytest.raises(StateRefused, match="PROVENANCE"):
            match operation:
                case "queue":
                    other.queue(owner, None, origin=learned)
                case "depart":
                    other.depart(owner, origin=departed)
                case unreachable:
                    assert_never(unreachable)
        assert calls == []
    assert owner.snapshot() == saved


def test_actual_constructor_failure_still_restores_process_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual unpriced admission passes, but runtime construction faults after seeding.
    api = _api()
    binding, supplied = _fresh_native_input()
    factory = api.NativeAccountFactory(
        binding.cost_presentation, binding.context, supplied.config, binding.fx_rates
    )

    def fresh(*, provider_config: ProviderConfig, config: SimulatorConfig) -> Simulator:
        random.seed(config.random_seed)
        raise RuntimeError("controlled constructor fault")

    monkeypatch.setattr(api, "Simulator", fresh)
    before = random.getstate()
    with pytest.raises(RuntimeError, match="controlled constructor fault"):
        factory.create(binding.opening, clock=binding.opening_clock)
    assert random.getstate() == before


@pytest.mark.parametrize("damage", ["cost", "rates", "fingerprint"])
def test_factory_refuses_false_model_context_before_runtime_construction(
    damage: Literal["cost", "rates", "fingerprint"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual unpriced models and only contradictory provenance metadata.
    api = _api()
    binding, supplied = _fresh_native_input()
    context = binding.context
    match damage:
        case "cost":
            context = replace(context, cost_scenario_id="different-cost-metadata")
        case "rates":
            context = replace(
                context,
                input_bindings=tuple(
                    sorted((*context.input_bindings, ("fx_rates", "0" * 64)))
                ),
            )
        case "fingerprint":
            context = replace(context, simulator_fingerprint="0" * 64)
        case unreachable:
            assert_never(unreachable)

    def fresh(*, provider_config: ProviderConfig, config: SimulatorConfig) -> Simulator:
        raise AssertionError("false provenance entered Simulator construction")

    monkeypatch.setattr(api, "Simulator", fresh)
    # When/Then: actual empty rates remain empty; no FX observation is invented.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        api.NativeAccountFactory(
            binding.cost_presentation, context, supplied.config, binding.fx_rates
        )
