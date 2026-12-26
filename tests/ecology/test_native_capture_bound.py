"""Unpriced schema/scalar admission for the explicit native serialization counter."""

import importlib
import importlib.util
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from types import ModuleType
from typing import Never

import pytest
from pydantic_core import TzInfo

from liq.core import PortfolioState
from liq.core.enums import OrderSide
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters.native_account_state import (
    NativeEcologyAccountState,
)
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.sim.continuation import SimulatorContinuation
from tests.ecology.test_native_account_metadata import _fresh_native_input


def _counter_api() -> ModuleType:
    name = "liq.evolution.ecology.adapters.native_account_capture"
    assert importlib.util.find_spec(name) is not None, (
        "native capture requires a source-bound counter before any serializer"
    )
    return importlib.import_module(name)


def _unpriced() -> tuple[NativeEcologyAccountState, native.NativeAccountBindings]:
    bindings, simulator = _fresh_native_input()
    account = native.NativeEcologyAccount.begin(bindings, fresh_simulator=simulator)
    saved = account.snapshot()
    assert saved.native_fragment is not None
    return native.decode_native_state(saved.native_fragment), bindings


def test_unpriced_counter_covers_actual_legacy_bytes_without_invoking_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _counter_api()
    state, bindings = _unpriced()
    baseline = native.encode_native_state(state)
    # Software admission happens once before the payload traversal traps.
    api._admitted_runtime()

    def forbidden(_state: SimulatorContinuation) -> Never:
        raise AssertionError("pre-count invoked an encoding allocator")

    monkeypatch.setattr(type(state.native), "to_bytes", forbidden)
    monkeypatch.setattr("json.dumps", forbidden)
    bound = api.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    assert bound.owner_id == state.owner_id
    assert bound.payload_bytes >= len(baseline)
    assert bound.working_bytes >= 1024


@pytest.mark.parametrize("field", ["cash", "unsettled_cash"])
@pytest.mark.parametrize("value", [True, Decimal("NaN"), Decimal("Infinity")])
def test_counter_refuses_wrong_native_scalar_before_any_encoder(
    field: str, value: bool | Decimal, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _counter_api()
    state, bindings = _unpriced()
    account = replace(state.native.native_checkpoint.account_state, **{field: value})
    checkpoint = replace(state.native.native_checkpoint, account_state=account)
    damaged = replace(state, native=replace(state.native, native_checkpoint=checkpoint))

    def forbidden(_state: SimulatorContinuation) -> Never:
        raise AssertionError("malformed scalar reached an encoder")

    monkeypatch.setattr(type(state.native), "to_bytes", forbidden)
    with pytest.raises(StateRefused):
        api.native_encoding_bound(damaged, fx_rates=bindings.fx_rates)
    assert state.native.native_checkpoint.account_state.cash.is_finite()


def test_counter_independent_field_seal_refuses_schema_growth_before_getattr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _counter_api()
    state, bindings = _unpriced()
    traversal = importlib.import_module(
        "liq.evolution.ecology.adapters.native_account_capture_measure"
    )
    declared = traversal._SCHEMAS[type(state.native)]
    monkeypatch.setitem(
        traversal._SCHEMAS, type(state.native), (*declared, "future_field")
    )
    with pytest.raises(StateRefused):
        api.native_encoding_bound(state, fx_rates=bindings.fx_rates)


def test_counter_refuses_unsupported_abi_before_decimal_precount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _counter_api()
    state, bindings = _unpriced()
    api._admitted_runtime.cache_clear()
    monkeypatch.setattr(api.struct, "calcsize", lambda format: 4)
    with pytest.raises(StateRefused, match="PROVENANCE"):
        api.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    api._admitted_runtime.cache_clear()


@pytest.mark.parametrize(
    "value", ["ascii", "\x7f" * 257, "ß" * 257, "漢" * 257, "😀" * 129]
)
def test_scalar_cold_and_warm_utf8_counter_covers_actual_neutral_encoding(
    value: str,
) -> None:
    _counter_api()
    sizes = importlib.import_module(
        "liq.evolution.ecology.adapters.native_account_capture_size"
    )
    cold = sizes._text(value)
    actual = value.encode("utf-8")
    actual_ascii_json = json.dumps(value, ensure_ascii=True)
    warm = sizes._text(value)
    assert cold == warm
    assert cold.packed >= len(actual)
    assert cold.ascii_json >= len(actual_ascii_json)
    if value.isascii():
        assert cold.cache_bytes == 0
    else:
        assert cold.cache_bytes >= len(actual) + 1
        assert cold.scalar_peak >= 512


class UnsupportedTimezone(tzinfo):
    def utcoffset(self, value: datetime | None) -> timedelta:
        raise AssertionError("counter called an unsupported timezone callback")

    def dst(self, value: datetime | None) -> timedelta:
        raise AssertionError("counter called an unsupported timezone callback")


@pytest.mark.parametrize("zone", [UTC, TzInfo(0)])
def test_counter_admits_actual_fixed_utc_timestamp_classes(zone: tzinfo) -> None:
    _counter_api()
    sizes = importlib.import_module(
        "liq.evolution.ecology.adapters.native_account_capture_size"
    )
    value = datetime(2026, 1, 1, tzinfo=zone)
    result = sizes._scalar(value, "native")
    assert result.packed >= 15


def test_counter_rejects_custom_timezone_before_its_callbacks() -> None:
    _counter_api()
    sizes = importlib.import_module(
        "liq.evolution.ecology.adapters.native_account_capture_size"
    )
    value = datetime(2026, 1, 1, tzinfo=UnsupportedTimezone())
    with pytest.raises(StateRefused, match="CLOCK"):
        sizes._scalar(value, "native")


def test_counter_admits_special_serializer_source_before_traversal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _counter_api()
    state, bindings = _unpriced()
    actual_source = PortfolioState.serialize_orders.__code__.co_filename
    original_digest = api._binary_sha256

    def changed_source(path: str) -> str:
        return "0" * 64 if path == actual_source else original_digest(path)

    api._admitted_runtime.cache_clear()
    monkeypatch.setattr(api, "_binary_sha256", changed_source)
    try:
        with pytest.raises(StateRefused, match="PROVENANCE"):
            api.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    finally:
        api._admitted_runtime.cache_clear()


def test_counter_refuses_enum_callback_drift_without_formatting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _counter_api()
    state, bindings = _unpriced()

    def unsupported_str(self: OrderSide) -> Never:
        raise AssertionError("counter invoked a changed enum formatting callback")

    api._admitted_runtime.cache_clear()
    monkeypatch.setattr(OrderSide, "__str__", unsupported_str)
    try:
        with pytest.raises(StateRefused, match="PROVENANCE"):
            api.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    finally:
        api._admitted_runtime.cache_clear()
