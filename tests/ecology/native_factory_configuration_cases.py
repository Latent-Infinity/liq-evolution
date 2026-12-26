"""Owned serializer spies for actual factory configuration call sites."""

import sys
from types import SimpleNamespace

import pytest


def field_failure(c, monkeypatch, field, route):
    from liq.sim import config_serialization as shared
    from liq.sim.config import ProviderConfig, SimulatorConfig

    held = c.held
    monkeypatch.setattr(shared, "SchemaSerializer", c.shared_serializer)
    monkeypatch.setattr(shared, "_configuration_schema", c.shared_schema)
    provider = ProviderConfig(
        name="metadata",
        asset_classes=["metadata"],
        fee_model="metadata",
        slippage_model="metadata",
    )
    simulator = SimulatorConfig()
    held.checkpoint.provider_config, held.checkpoint.simulator_config = (
        provider,
        simulator,
    )
    monkeypatch.setattr(held.factory, "_configuration_json", held.configuration_json)
    model = simulator if field == "initial_capital" else provider
    original, primary, calls = (
        shared._decimal_text,
        MemoryError("owned factory decimal"),
        [],
    )

    def callback(value):
        if value is getattr(model, field):
            calls.append(value)
            raise primary
        return original(value)

    monkeypatch.setattr(shared, "_decimal_text", callback)
    if route == "initialize":
        monkeypatch.setattr(c.adapter, "resolved_provider_config", lambda: provider)
        for name, value in (
            ("presentation", c.adapter),
            ("context", c.context),
            ("fx_rates", {}),
        ):
            object.__setattr__(held.selected, name, value)
        invoke = lambda: held.factory.NativeAccountFactory.__post_init__(
            held.selected, simulator
        )
    else:
        invoke = lambda: held.invoke("decoded")
    return SimpleNamespace(invoke=invoke, calls=calls, primary=primary)


def shape_failure(c, monkeypatch, kind, entry, occurrence):
    from pydantic_core import PydanticSerializationError

    from liq.sim import continuation_context as context_module

    class OwnedMarker(ValueError):
        pass

    marker = getattr(c.held.factory, "_ConfigurationShapeRefused", OwnedMarker)

    class Subclass(marker):
        pass

    primary = {
        "exact": marker("STATE"),
        "subclass": Subclass("STATE"),
        "value": ValueError("owned value"),
        "memory": MemoryError("owned memory"),
        "core": PydanticSerializationError("owned core"),
        "cancel": KeyboardInterrupt("owned cancel"),
    }[kind]
    cause = marker("STATE") if kind == "core" else LookupError("owned cause")
    prior = ArithmeticError("owned context")
    try:
        raise prior
    except ArithmeticError:
        try:
            raise primary from cause
        except type(primary):
            tail = primary.__traceback__
    events, digests = [], []

    class Serializer:
        def to_json(self, model):
            return SimpleNamespace(decode=lambda: model.value)

        def to_python(self, model, *, mode, warnings):
            assert mode == "json"
            return {"value": model.value}

    def builder(model):
        events.append(model)
        if len(events) == occurrence:
            raise primary
        return Serializer()

    shared = sys.modules.get("liq.sim.config_serialization")
    if shared is not None:
        monkeypatch.setattr(shared, "_configuration_serializer", builder)
    else:
        monkeypatch.setattr(
            c.held.factory,
            "_shared_configuration_json",
            lambda model: builder(model).to_json(model).decode(),
            raising=False,
        )
    if entry == "fingerprint":
        c.provider.fee_params, c.provider.slippage_params = {}, {}
        monkeypatch.setattr(
            c.Model,
            "model_dump",
            lambda self, **_kwargs: {"value": self.value},
            raising=False,
        )
        monkeypatch.setattr(
            c.Model,
            "model_validate",
            classmethod(
                lambda cls, value, **_kwargs: (
                    c.provider if value["value"] == "provider" else c.simulator
                )
            ),
            raising=False,
        )
        original = c.held.factory.ContinuationContext.for_configuration
        original_digest = context_module._digest

        def digest(value):
            digests.append(value)
            return original_digest(value)

        def configuration(provider, simulator, **kwargs):
            context_module._configuration_fingerprint(provider, simulator)
            return original(provider, simulator, **kwargs)

        monkeypatch.setattr(context_module, "_digest", digest)
        monkeypatch.setattr(
            c.held.factory.ContinuationContext, "for_configuration", configuration
        )
    return SimpleNamespace(
        primary=primary,
        cause=cause,
        context=prior,
        tail=tail,
        events=events,
        digests=digests,
    )


@pytest.fixture
def connected(held, monkeypatch):
    factory = held.factory
    monkeypatch.setattr(factory, "_configuration_json", held.configuration_json)
    calls, failures, schema, config, fresh = [], {}, object(), {"fixed": True}, []

    def event(name, *values):
        calls.append((name, *values))
        failure = failures.get(
            (name, sum(x[0] == name for x in calls)), failures.get(name)
        )
        if failure is not None:
            raise failure

    class Encoded:
        def __init__(self, model):
            self.model = model

        def decode(self):
            event("decode", self.model)
            return self.model.value

    class Fresh:
        def __init__(self, selected, *, config):
            event("construct", selected, config)
            assert selected is schema and config is shared_config
            fresh.append(self)

        def to_json(self, model):
            event("serialize", model)
            return Encoded(model)

    class Shared:
        def __reduce__(self):
            event("reduce")
            return pair[0]

    class Model:
        __pydantic_core_schema__ = schema
        __pydantic_serializer__ = Shared()

        def __init__(self, value):
            self.value = value
            self.initial_capital, self.min_order_delay_bars = 1, 1
            self.funding = SimpleNamespace(enabled=False)
            self.pdt_enabled, self.account_currency = False, "USD"

        def model_dump_json(self):
            event("legacy", self)
            return self.value

    shared_config = config
    pair = [(Fresh, (schema, config))]
    provider, simulator = Model("provider"), Model("config")
    held.checkpoint.provider_config, held.checkpoint.simulator_config = (
        provider,
        simulator,
    )
    presentation = held.selected.presentation
    context = SimpleNamespace(
        execution_profile=factory.ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        cost_scenario_id="owned",
        maximum_position_exposure=0.5,
        min_order_delay_bars=1,
        validate_rates=lambda **_kwargs: event("rates"),
    )
    for name in (
        "run_id",
        "owner_id",
        "config_hash",
        "source_hash",
        "dependency_versions",
        "input_bindings",
        "instrument",
    ):
        setattr(context, name, object())
    adapter = SimpleNamespace(
        resolved_provider_config=lambda: provider,
        cost_scenario_id="owned",
        maximum_position_exposure=0.5,
        minimum_delay_bars=1,
    )
    monkeypatch.setattr(
        factory.ContinuationContext,
        "for_configuration",
        lambda *_args, **_kwargs: context,
    )
    monkeypatch.setattr(factory, "SchemaSerializer", Fresh, raising=False)
    shared = sys.modules["liq.sim.config_serialization"]
    shared_serializer, shared_schema = (
        shared.SchemaSerializer,
        shared._configuration_schema,
    )
    monkeypatch.setattr(shared, "SchemaSerializer", Fresh)
    monkeypatch.setattr(
        shared,
        "_configuration_schema",
        lambda model: type(model).__pydantic_core_schema__,
    )

    def invoke(route):
        if route == "initialize":
            object.__setattr__(held.selected, "presentation", adapter)
            object.__setattr__(held.selected, "context", context)
            object.__setattr__(held.selected, "fx_rates", {})
            return factory.NativeAccountFactory.__post_init__(held.selected, simulator)
        object.__setattr__(held.selected, "presentation", presentation)
        return held.invoke("decoded")

    return SimpleNamespace(
        held=held,
        calls=calls,
        failures=failures,
        pair=pair,
        Fresh=Fresh,
        schema=schema,
        config=config,
        fresh=fresh,
        provider=provider,
        simulator=simulator,
        invoke=invoke,
        Model=Model,
        adapter=adapter,
        context=context,
        shared_serializer=shared_serializer,
        shared_schema=shared_schema,
    )
