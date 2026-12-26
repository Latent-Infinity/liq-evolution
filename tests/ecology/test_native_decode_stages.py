"""Native Wire and assembly stages with all financial boundaries intercepted."""

from dataclasses import fields
from types import SimpleNamespace

import pytest

from . import test_native_capture_source_profile as profile_cases

owned = profile_cases.owned


@pytest.fixture
def held(monkeypatch):
    from liq.evolution.ecology.adapters import native_account_codec as api

    events, failures = [], {}
    names = tuple(field.name for field in fields(api.NativeAccountMetadata))
    metadata = SimpleNamespace(**{name: object() for name in names})
    wire = SimpleNamespace(version=2, metadata=metadata, native_payload="opaque-hex")
    native, state, payload = object(), object(), b"opaque-neutral-wire"
    mappings = []

    def effect(name):
        events.append(name)
        if name in failures:
            raise failures[name]

    def parse(_cls, supplied):
        assert supplied is payload
        effect("wire")
        return wire

    class Bytes:
        @staticmethod
        def fromhex(supplied):
            assert supplied is wire.native_payload
            effect("hex")
            return payload

    def continuation(_cls, supplied):
        assert supplied is payload
        effect("native")
        return native

    def assemble(**values):
        effect("assemble")
        mappings.append(values)
        return state

    def graph(supplied):
        assert supplied is state
        effect("graph")

    monkeypatch.setattr(api._Wire, "model_validate_json", classmethod(parse))
    monkeypatch.setattr(api, "bytes", Bytes, raising=False)
    monkeypatch.setattr(
        api.SimulatorContinuation, "from_bytes", classmethod(continuation)
    )
    monkeypatch.setattr(api, "NativeEcologyAccountState", assemble)
    monkeypatch.setattr(api, "_check_graph", graph)
    return SimpleNamespace(
        api=api,
        metadata=metadata,
        wire=wire,
        native=native,
        state=state,
        payload=payload,
        events=events,
        failures=failures,
        mappings=mappings,
        names=names,
        effect=effect,
    )


def test_wire_stage_checks_only_wire_and_version(held):
    assert held.api._parse_wire(held.payload) is held.wire
    assert held.events == ["wire"]


def test_assembly_stage_preserves_every_field_and_native_identity(held):
    assert held.api._assemble_state(held.metadata, held.native) is held.state
    assert held.events == ["assemble"]
    values = held.mappings[0]
    assert tuple(values) == (*held.names, "native")
    assert all(values[name] is getattr(held.metadata, name) for name in held.names)
    assert values["native"] is held.native


def test_public_wrapper_calls_fixed_stages_and_native_before_assembly(
    held, monkeypatch
):
    def parse(payload):
        assert payload is held.payload
        held.effect("parse-stage")
        return held.wire

    def assemble(metadata, native):
        assert metadata is held.metadata and native is held.native
        held.effect("assembly-stage")
        return held.state

    monkeypatch.setattr(held.api, "_parse_wire", parse, raising=False)
    monkeypatch.setattr(held.api, "_assemble_state", assemble, raising=False)
    assert held.api.decode_native_state(held.payload) is held.state
    assert held.events == ["parse-stage", "hex", "native", "assembly-stage", "graph"]


def test_actual_public_route_preserves_field_mapping_and_full_order(held):
    assert held.api.decode_native_state(held.payload) is held.state
    assert held.events == ["wire", "hex", "native", "assemble", "graph"]
    assert held.mappings[0]["native"] is held.native


@pytest.mark.parametrize("version", [0, 1, 3, True, "2"])
def test_profile_refusal_precedes_hex_native_and_assembly(held, version):
    held.wire.version = version
    with pytest.raises(held.api.StateRefused, match="PROFILE"):
        held.api.decode_native_state(held.payload)
    assert held.events == ["wire"] and held.mappings == []


@pytest.mark.parametrize("stage", ["wire", "hex", "native", "assemble", "graph"])
@pytest.mark.parametrize("error_type", [ValueError, ArithmeticError])
def test_public_translation_keeps_state_category_without_exposing_data(
    held, stage, error_type
):
    primary = error_type("owned failure")
    held.failures[stage] = primary
    with pytest.raises(held.api.StateRefused, match="STATE") as caught:
        held.api.decode_native_state(held.payload)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert caught.value.__context__ is primary and held.events[-1] == stage


@pytest.mark.parametrize("stage", ["wire", "hex", "native", "assemble", "graph"])
def test_existing_state_refusal_is_not_translated_again(held, stage):
    primary = held.api.StateRefused("PROVENANCE")
    held.failures[stage] = primary
    with pytest.raises(held.api.StateRefused) as caught:
        held.api.decode_native_state(held.payload)
    assert caught.value is primary and held.events[-1] == stage


@pytest.mark.parametrize("stage", ["wire", "hex", "native", "assemble", "graph"])
def test_cancellation_preserves_original_chain_without_later_effects(held, stage):
    cause, context, primary = (
        LookupError("cause"),
        ArithmeticError("context"),
        KeyboardInterrupt(),
    )
    try:
        raise context
    except ArithmeticError:
        try:
            raise primary from cause
        except KeyboardInterrupt:
            tail = primary.__traceback__
    held.failures[stage] = primary
    with pytest.raises(KeyboardInterrupt) as caught:
        held.api.decode_native_state(held.payload)
    assert caught.value is primary and primary.__cause__ is cause
    assert primary.__context__ is context
    trace = primary.__traceback__
    while trace is not None and trace is not tail:
        trace = trace.tb_next
    assert trace is tail and held.events[-1] == stage


def test_private_wire_stage_leaves_translator_to_public_wrapper(held):
    primary = ValueError("owned wire stop")
    held.failures["wire"] = primary
    with pytest.raises(ValueError) as caught:
        held.api._parse_wire(held.payload)
    assert caught.value is primary and held.events == ["wire"]


def test_private_assembly_does_not_invoke_native_or_graph_validation(held):
    primary = ValueError("owned assembly stop")
    held.failures["assemble"] = primary
    with pytest.raises(ValueError) as caught:
        held.api._assemble_state(held.metadata, held.native)
    assert caught.value is primary and held.events == ["assemble"]


def test_continuation_error_keeps_existing_local_translation(held):
    primary = held.api.ContinuationError("owned native validation refusal")
    held.failures["native"] = primary
    with pytest.raises(held.api.StateRefused, match="STATE") as caught:
        held.api.decode_native_state(held.payload)
    assert caught.value.__cause__ is None and caught.value.__context__ is primary
    assert held.events == ["wire", "hex", "native"]


@pytest.mark.parametrize(
    "digest",
    [
        "d0d556add313c07c087719e75004a0ec736e197572d9df066e7a16fc31826477",
        "c718fbf21273b05bff5ad8452ee4686983e877df302b4f607fdc68142c0f54b8",
        "0" * 64,
    ],
)
def test_sdk_source_profile_accepts_reviewed_and_refuses_stale_or_foreign(
    owned, digest
):
    import hashlib
    from pathlib import Path

    from liq.sim import continuation_codec

    index = 6
    source = Path(continuation_codec._encode_model.__code__.co_filename)
    assert source == Path(continuation_codec.__file__)
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    assert actual == "d0d556add313c07c087719e75004a0ec736e197572d9df066e7a16fc31826477"
    assert actual == owned.api.EXPECTED_SERIALIZER_SOURCE_SHA256[index]
    owned.digests[owned.sources[index]] = digest
    if digest == actual:
        assert owned.run() is None
        assert owned.calls == [*profile_cases.BINARIES, *owned.sources]
    else:
        with pytest.raises(owned.api.StateRefused, match="PROVENANCE"):
            owned.run()
        assert owned.calls == [*profile_cases.BINARIES, *owned.sources[: index + 1]]
