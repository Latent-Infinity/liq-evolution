"""Actual source collector/admission bridge without serializer or financial bodies."""

import hashlib
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest

from . import test_native_capture_source_profile as profile_cases

owned = profile_cases.owned
CONTEXT = "157885d5ea7c383e36035c6b496d73069ebbcf0fc77631fb4fd2d0f3e11101ce"
SHARED = "aa9806d788013cd635cc3c741eed8a7d6a69af9d13d263e2219dfeb9422cb9e2"
STALE_CONTEXT = "251c1dd45e18f2b8bd5df9eef9b1efa968858aab04a1d5a5cd33ae7eb54c02d8"


def source_digest(path, expected):
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert actual == expected
    return actual


@pytest.fixture
def bridge(owned):
    from liq.evolution.ecology.adapters import native_account_capture_measure as measure

    workspace = Path(__file__).resolve().parents[3]
    context = workspace / "liq-sim/src/liq/sim/continuation_context.py"
    shared = workspace / "liq-sim/src/liq/sim/config_serialization.py"
    assert Path(measure.nc._configuration_fingerprint.__code__.co_filename) == context
    assert Path(measure.nc._configuration_projection.__code__.co_filename) == shared
    context_hash = source_digest(context, CONTEXT)
    shared_hash = source_digest(shared, SHARED)
    facts = dict(vars(measure))
    facts["nc"] = SimpleNamespace(**vars(measure.nc))
    facts["config"] = SimpleNamespace(**vars(measure.config))
    producer = FunctionType(measure.serializer_source_files.__code__, facts)
    selected = producer()
    original = owned.api.EXPECTED_SERIALIZER_SOURCE_SHA256
    assert len(original) == len(selected) == 29
    owned.sources[:] = selected
    owned.digests.update(zip(selected, original, strict=True))
    for index in profile_cases.CURRENT:
        owned.digests[selected[index]] = profile_cases.current_digest(index)
    owned.digests[selected[6]] = source_digest(
        workspace / "liq-sim/src/liq/sim/continuation_codec.py",
        "d0d556add313c07c087719e75004a0ec736e197572d9df066e7a16fc31826477",
    )
    owned.digests[selected[7]] = context_hash
    owned.digests[str(shared)] = shared_hash
    owned.facts["serializer_source_files"] = producer
    target = (*original[:7], context_hash, *original[8:27], shared_hash, original[28])
    before = owned.api._admitted_runtime.cache_info()
    yield SimpleNamespace(
        admission=owned,
        producer=producer,
        producer_facts=facts,
        selected=selected,
        target=target,
        shared=str(shared),
    )
    assert owned.api._admitted_runtime.cache_info() == before


def reads(selected):
    return [*profile_cases.BINARIES, *selected]


def test_reviewed_configuration_dependencies_reach_actual_admission_together(bridge):
    admission = bridge.admission
    assert admission.run() is None
    assert len(bridge.selected) == 29 and bridge.selected[27] == bridge.shared
    assert admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] == bridge.target
    assert admission.calls == reads(bridge.selected)


def test_reviewed_table_requires_the_actual_connected_collector_dependency(bridge):
    admission = bridge.admission
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = bridge.target
    assert admission.run() is None
    assert len(bridge.selected) == 29 and bridge.producer() == bridge.selected
    assert admission.calls == reads(bridge.selected)


@pytest.mark.parametrize(
    "digest",
    [STALE_CONTEXT, "0" * 64, hashlib.sha256(b"owned foreign context").hexdigest()],
)
def test_context_replacement_refuses_at_original_position_before_helper(bridge, digest):
    admission = bridge.admission
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = bridge.target
    admission.digests[bridge.selected[7]] = digest
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == reads(bridge.selected[:8])
    assert bridge.shared not in admission.calls


@pytest.mark.parametrize(
    "digest", ["0" * 64, hashlib.sha256(b"owned foreign shared serializer").hexdigest()]
)
def test_shared_source_replacement_refuses_before_appended_utility(bridge, digest):
    admission = bridge.admission
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = bridge.target
    admission.digests[bridge.shared] = digest
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert len(bridge.selected) == 29
    assert admission.calls == reads(bridge.selected[:28])


def test_collector_follows_connected_projection_and_keeps_entire_prefix(bridge):
    admission = bridge.admission
    foreign = "/owned/foreign-configuration-helper.py"
    bridge.producer_facts["nc"]._configuration_projection = SimpleNamespace(
        __code__=SimpleNamespace(co_filename=foreign)
    )
    selected = bridge.producer()
    assert len(selected) == 29 and selected[:27] == bridge.selected[:27]
    assert selected[27] == foreign and selected[28] == bridge.selected[28]
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = bridge.target
    admission.digests[foreign] = hashlib.sha256(
        b"owned foreign helper source"
    ).hexdigest()
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == reads(selected[:28])


@pytest.mark.parametrize(
    "fault,stop",
    [
        ("omitted", None),
        ("duplicate", 27),
        ("substitute", 27),
        ("misplaced", 7),
        ("reordered", 26),
    ],
)
def test_collector_source_count_order_and_final_selector_are_mandatory(
    bridge, fault, stop
):
    admission = bridge.admission
    selected = list(bridge.producer())
    assert len(selected) == 29
    if fault == "omitted":
        selected.pop(27)
    elif fault == "duplicate":
        selected[27] = selected[26]
    elif fault == "substitute":
        selected[27] = selected[22]
    elif fault == "misplaced":
        selected.insert(7, selected.pop(27))
    else:
        assert fault == "reordered"
        selected[27], selected[26] = selected[26], selected[27]
    assert selected[-1] == bridge.selected[28]
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = bridge.target
    admission.facts["serializer_source_files"] = lambda: tuple(selected)
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == reads([] if stop is None else selected[: stop + 1])


@pytest.mark.parametrize("missing", ["table", "producer"])
def test_neither_table_nor_producer_half_can_supply_admission_alone(bridge, missing):
    admission = bridge.admission
    selected = bridge.producer()
    assert len(selected) == 29
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = (
        bridge.target[:27] + bridge.target[28:] if missing == "table" else bridge.target
    )
    admission.facts["serializer_source_files"] = lambda: (
        selected if missing == "table" else selected[:27] + selected[28:]
    )
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == list(profile_cases.BINARIES)


@pytest.mark.parametrize(
    "target",
    [
        "AssetClass",
        "Currency",
        "OrderSide",
        "OrderType",
        "TimeInForce",
        "config.FillPolicy",
        "nc.ExecutionProfile",
    ],
)
def test_actual_collector_preserves_enum_string_behavior_refusal(bridge, target):
    holder, _, name = target.rpartition(".")
    foreign = SimpleNamespace(__str__=object())
    if holder:
        setattr(bridge.producer_facts[holder], name, foreign)
    else:
        bridge.producer_facts[name] = foreign
    with pytest.raises(bridge.admission.api.StateRefused, match="PROVENANCE"):
        bridge.producer()
    assert bridge.admission.calls == []
