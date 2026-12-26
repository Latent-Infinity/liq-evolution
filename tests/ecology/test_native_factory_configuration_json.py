"""Fixed factory serializer wiring and bounded nonfinancial config parity."""

import pytest

from . import native_factory_configuration_cases as configuration_cases
from . import native_restore_once_cases as cases

held = cases.held
connected = configuration_cases.connected


@pytest.mark.parametrize(
    "field",
    [
        "initial_margin_rate",
        "maintenance_margin_rate",
        "borrow_rate_annual",
        "pdt_min_equity",
        "initial_capital",
    ],
)
@pytest.mark.parametrize("route", ["initialize", "decoded"])
def test_both_actual_factory_calls_refuse_each_decimal_callback(
    connected, monkeypatch, field, route
):
    from pydantic_core import PydanticSerializationError

    s = configuration_cases.field_failure(connected, monkeypatch, field, route)
    with pytest.raises(PydanticSerializationError):
        s.invoke()
    assert len(s.calls) == 1 and not connected.held.events
    assert s.primary.__cause__ is None and s.primary.__context__ is None


@pytest.mark.parametrize(
    "route,entry,occurrence",
    [("initialize", "json", 1), ("decoded", "json", 1)]
    + [("initialize", "fingerprint", n) for n in (1, 2, 3, 4)],
)
@pytest.mark.parametrize(
    "kind", ["exact", "subclass", "value", "memory", "core", "cancel"]
)
def test_both_actual_factory_calls_map_only_exact_shape_marker(
    connected, monkeypatch, route, entry, occurrence, kind
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    c = connected
    s = configuration_cases.shape_failure(c, monkeypatch, kind, entry, occurrence)
    expected = StateRefused if kind == "exact" else type(s.primary)
    with pytest.raises(expected) as caught:
        c.invoke(route)
    if kind == "exact":
        assert caught.value.args == ("STATE",)
        assert caught.value.__context__ is s.primary and caught.value.__cause__ is None
        assert caught.value.__suppress_context__
    else:
        assert caught.value is s.primary
        trace = s.primary.__traceback__
        while trace is not None and trace is not s.tail:
            trace = trace.tb_next
        assert trace is s.tail
    assert s.primary.__cause__ is s.cause and s.primary.__context__ is s.context
    assert len(s.events) == occurrence and not c.held.events
    assert not c.fresh
    if entry == "fingerprint":
        assert len(s.digests) == {1: 0, 2: 0, 3: 1, 4: 3}[occurrence]
        assert not c.calls


@pytest.mark.parametrize("route", ["initialize", "decoded"])
def test_both_actual_factory_calls_delegate_shared_json(connected, monkeypatch, route):
    c = connected
    calls = []

    def shared(model):
        calls.append(model)
        return model.value

    monkeypatch.setattr(
        c.held.factory, "_shared_configuration_json", shared, raising=False
    )
    c.invoke(route)
    assert calls == [c.provider, c.simulator]
    assert not c.fresh


@pytest.mark.parametrize("route", ["initialize", "decoded"])
def test_both_actual_factory_calls_use_fresh_fixed_serializer_in_order(
    connected, route
):
    c = connected
    shared = c.Model.__pydantic_serializer__
    c.invoke(route)
    assert [call[0] for call in c.calls] == (
        ["rates"] if route == "initialize" else []
    ) + ["reduce", "construct", "serialize", "decode"] * 2
    assert [call[1] for call in c.calls if call[0] == "serialize"] == [
        c.provider,
        c.simulator,
    ]
    assert len(c.fresh) == 2 and c.fresh[0] is not c.fresh[1]
    assert c.Model.__pydantic_serializer__ is shared
    assert c.Model.__pydantic_core_schema__ is c.schema and c.config == {"fixed": True}
    if route == "initialize":
        assert c.held.selected._provider_json is c.provider.value
        assert c.held.selected._simulator_json is c.simulator.value


@pytest.mark.parametrize("route", ["initialize", "decoded"])
@pytest.mark.parametrize("kind", ["constructor", "schema", "argument_count", "pair"])
def test_reducer_refusal_precedes_fresh_construction_and_later_effects(
    connected, route, kind
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    c = connected
    c.pair[0] = {
        "constructor": (object, (c.schema, c.config)),
        "schema": (c.Fresh, (object(), c.config)),
        "argument_count": (c.Fresh, (c.schema,)),
        "pair": (),
    }[kind]
    expected = ValueError if kind == "pair" else StateRefused
    with pytest.raises(expected) as caught:
        c.invoke(route)
    assert type(caught.value) is expected
    if kind != "pair":
        assert caught.value.args == ("STATE",)
    assert not c.fresh and not c.held.events
    assert [call[0] for call in c.calls][-1] == "reduce"


@pytest.mark.parametrize("route", ["initialize", "decoded"])
@pytest.mark.parametrize("stage", ["reduce", "construct", "serialize", "decode"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("occurrence", [1, 2])
def test_serializer_primary_cause_context_and_cancellation_stop_later_effects(
    connected, route, stage, error_type, occurrence
):
    primary, cause, context = (
        error_type("owned stop"),
        LookupError("owned cause"),
        ArithmeticError("owned context"),
    )
    try:
        raise context
    except ArithmeticError:
        try:
            raise primary from cause
        except error_type:
            tail = primary.__traceback__
    c = connected
    c.failures[(stage, occurrence)] = primary
    with pytest.raises(error_type) as caught:
        c.invoke(route)
    assert (
        caught.value is primary
        and primary.__cause__ is cause
        and primary.__context__ is context
    )
    trace = primary.__traceback__
    while trace is not None and trace is not tail:
        trace = trace.tb_next
    assert trace is tail and c.calls[-1][0] == stage and not c.held.events
    assert sum(call[0] == stage for call in c.calls) == occurrence


@pytest.mark.parametrize("field", ["provider", "simulator"])
def test_actual_string_tuple_mismatch_precedes_ports_and_owner(connected, field):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    c = connected
    getattr(c, field).value = "foreign"
    with pytest.raises(StateRefused, match="PROVENANCE"):
        c.invoke("decoded")
    assert [call[0] for call in c.calls] == [
        "reduce",
        "construct",
        "serialize",
        "decode",
    ] * 2
    assert not c.held.events


@pytest.mark.parametrize("case", range(8))
def test_fixed_configuration_parity(case):
    from pathlib import Path

    from liq.evolution.ecology.adapters.native_account_factory import (
        _configuration_json,
    )
    from liq.sim.config import ProviderConfig, SimulatorConfig

    if case % 2 == 0:
        options = [
            {},
            {"fee_params": {"escaped": '"\\\n\t', "é": [None, True, 1, 0.25]}},
            {"margin_type": "metadata", "borrow_rate_annual": None},
            {"slippage_params": {"nested": {"é": [False, {"x": "λ"}]}}},
        ][case // 2]
        model = ProviderConfig(
            name="metadata",
            asset_classes=["metadata"],
            fee_model="metadata",
            slippage_model="metadata",
            **options,
        )
    else:
        options = [
            {},
            {"benchmark_symbol": 'é"\\\n', "log_level": "metadata"},
            {
                "checkpoint_dir": Path("relative/é"),
                "log_to_file": True,
                "log_file_path": Path("relative/λ.log"),
            },
            {
                "max_daily_loss_pct": 0.25,
                "max_drawdown_pct": 0.25,
                "log_file_path": None,
            },
        ][case // 2]
        model = SimulatorConfig(**options)
    serializer, schema = (
        type(model).__pydantic_serializer__,
        type(model).__pydantic_core_schema__,
    )
    constructor, args = serializer.__reduce__()
    expected = model.model_dump_json()
    assert _configuration_json(model) == expected
    if case == 0:
        large = ProviderConfig(
            name="metadata",
            asset_classes=["metadata"],
            fee_model="metadata",
            slippage_model="metadata",
            fee_params={"history": "x" * 8192},
        )
        assert len(large.model_dump_json()) > 8192
        assert _configuration_json(model) == expected == model.model_dump_json()
    assert (
        type(model).__pydantic_serializer__ is serializer
        and type(model).__pydantic_core_schema__ is schema
    )
    next_constructor, next_args = serializer.__reduce__()
    assert (
        next_constructor is constructor
        and next_args[0] is args[0]
        and next_args[1] is args[1]
    )
