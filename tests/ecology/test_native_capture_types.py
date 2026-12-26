"""Actual declared metadata domains and scalar copy bounds, without market inputs."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from liq.evolution.ecology.adapters import native_account_capture as api
from liq.evolution.ecology.adapters import native_account_capture_measure as traversal
from liq.evolution.ecology.adapters import native_account_capture_shape as shape
from liq.evolution.ecology.adapters import native_account_capture_size as sizes
from liq.evolution.ecology.checkpoint_state import StateRefused
from tests.ecology.test_native_capture_bound import _unpriced


@pytest.mark.parametrize("field", ["profile", "links", "observation"])
def test_counter_refuses_malformed_declared_local_shape(field: str) -> None:
    state, bindings = _unpriced()
    if field == "profile":
        damaged = replace(state, profile="unsupported")
    elif field == "links":
        damaged = replace(state, links=[])
    else:
        damaged = replace(state, observation=object())
    with pytest.raises(StateRefused, match="STATE"):
        api.native_encoding_bound(damaged, fx_rates=bindings.fx_rates)


def test_actual_any_metadata_hint_accepts_only_finite_json_shapes() -> None:
    api._admitted_runtime()
    state, _ = _unpriced()
    hint = (
        type(state.native.native_checkpoint.provider_config)
        .model_fields["fee_params"]
        .annotation
    )
    neutral = {"metadata": {"empty": {}, "labels": [None, True, "neutral"]}}
    shape.check_hint(hint, neutral)
    bound = traversal.measure(neutral, "json", frozenset())
    encoded = json.dumps(
        neutral, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    assert bound.ascii_json >= len(encoded)


@pytest.mark.parametrize("value", [float("nan"), {1: "neutral"}, ("neutral",)])
def test_actual_any_metadata_hint_refuses_nonfinite_key_and_tuple(
    value: object,
) -> None:
    api._admitted_runtime()
    state, _ = _unpriced()
    hint = (
        type(state.native.native_checkpoint.provider_config)
        .model_fields["fee_params"]
        .annotation
    )
    with pytest.raises(StateRefused, match="STATE"):
        shape.check_hint(hint, {"metadata": value})


@pytest.mark.parametrize("fault", ["unsupported", "cycle", "mapping-key"])
def test_metadata_measure_refuses_unclosed_objects_and_cycles(fault: str) -> None:
    api._admitted_runtime()
    value: object
    if fault == "unsupported":
        value = object()
    elif fault == "cycle":
        cyclic: dict[str, object] = {}
        cyclic["cycle"] = cyclic
        value = cyclic
    else:
        value = {1: "neutral"}
    with pytest.raises(StateRefused, match="STATE"):
        traversal.measure(value, "json", frozenset())


@pytest.mark.parametrize("value", ["\x00\t\n", '"\\\x7f'])
def test_scalar_control_and_escape_counts_cover_actual_json(value: str) -> None:
    api._admitted_runtime()
    bound = sizes._text(value)
    assert bound.ascii_json >= len(json.dumps(value, ensure_ascii=True))
    assert bound.packed >= len(value.encode("utf-8"))


@pytest.mark.parametrize("name", [".", "neutral-漢/leaf"])
def test_scalar_cold_path_counts_cover_actual_text_and_keep_input_cache_debt(
    name: str,
) -> None:
    api._admitted_runtime()
    path = Path(name)
    cold = sizes._scalar(path, "json")
    encoded = json.dumps(str(path), ensure_ascii=True)
    warm = sizes._scalar(path, "json")
    assert cold == warm
    assert cold.ascii_json >= len(encoded)
    # This tests byte counts; the input Path cache may persist as domain heap.


@pytest.mark.parametrize("value", [1 << 64, -(1 << 63) - 1, float("inf")])
def test_scalar_refuses_unencodable_integer_and_nonfinite_float(
    value: int | float,
) -> None:
    api._admitted_runtime()
    with pytest.raises(StateRefused, match="STATE"):
        sizes._scalar(value, "native")


def test_scalar_refuses_non_utc_fixed_timezone() -> None:
    api._admitted_runtime()
    stamp = datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(StateRefused, match="CLOCK"):
        sizes._scalar(stamp, "native")


def test_join_refuses_sum_overflow_without_allocating_a_payload() -> None:
    api._admitted_runtime()
    component = sizes._Size(1 << 62, 0, 0, 0)
    with pytest.raises(StateRefused, match="STATE"):
        sizes._join((component, component))
