"""Strict ephemeral encoding credits without provider or storage dependencies."""

import importlib
import importlib.util
import inspect
import sys
from dataclasses import FrozenInstanceError, fields, replace
from types import ModuleType

import pytest

from liq.evolution.ecology.checkpoint_state import StateRefused


def capture_api() -> ModuleType:
    from liq.evolution import ecology

    assert (
        importlib.util.find_spec(f"{ecology.__name__}.account_snapshot_capture")
        is not None
    ), "pure account snapshot capture API is required"
    return importlib.import_module(f"{ecology.__name__}.account_snapshot_capture")


def test_encoding_bound_keeps_exact_ephemeral_field_contract() -> None:
    api = capture_api()
    bound = api.SnapshotEncodingBound("owner", 0, 1)
    assert tuple(field.name for field in fields(bound)) == (
        "owner_id",
        "working_bytes",
        "payload_bytes",
        "rng_state_version",
    )
    assert (bound.owner_id, bound.working_bytes, bound.payload_bytes) == ("owner", 0, 1)
    assert bound.rng_state_version is None
    assert not hasattr(bound, "__dict__")
    assert "owner" not in repr(bound)
    with pytest.raises(FrozenInstanceError):
        bound.working_bytes = 1


@pytest.mark.parametrize("owner", ["", None, 1, True])
def test_encoding_bound_refuses_invalid_owner_identity(owner: str | int | None) -> None:
    api = capture_api()
    with pytest.raises(StateRefused, match="OWNER"):
        api.SnapshotEncodingBound(owner, 0, 1)


@pytest.mark.parametrize(
    ("working", "payload"),
    [
        (-1, 1),
        (0, 0),
        (0, -1),
        (True, 1),
        (0, True),
        (1.0, 1),
        (0, 1.0),
        (None, 1),
        (0, None),
        (min(sys.maxsize, (1 << 63) - 1), 1),
        (0, min(sys.maxsize, (1 << 63) - 1) + 1),
    ],
)
def test_encoding_bound_refuses_nonportable_or_noninteger_counts(
    working, payload
) -> None:
    api = capture_api()
    with pytest.raises(StateRefused, match="STATE"):
        api.SnapshotEncodingBound("owner", working, payload)


def test_encoding_bound_admits_exact_portable_total_without_losing_identity() -> None:
    api = capture_api()
    maximum = min(sys.maxsize, (1 << 63) - 1)
    label = "owner-" + chr(0x1F600)
    bound = api.SnapshotEncodingBound(label, maximum - 1, 1)
    assert bound.owner_id == label
    assert bound.working_bytes + bound.payload_bytes == maximum


@pytest.mark.parametrize("version", [2, 3])
def test_encoding_bound_carries_exact_supported_rng_version(version: int) -> None:
    api = capture_api()
    bound = api.SnapshotEncodingBound("owner", 0, 1, version)
    assert bound.rng_state_version == version


@pytest.mark.parametrize("version", [True, False, 1, 4, 2.0, "3"])
def test_encoding_bound_refuses_noncanonical_rng_version(version) -> None:
    api = capture_api()
    with pytest.raises(StateRefused, match="STATE"):
        api.SnapshotEncodingBound("owner", 0, 1, version)


@pytest.mark.parametrize("version", [2, 3, 2.0, 3.0])
def test_native_bound_reports_same_captured_rng_version_without_decoding_or_snapshot(
    version: int | float, monkeypatch: pytest.MonkeyPatch
) -> None:
    from liq.evolution.ecology.adapters import native_account as native
    from liq.evolution.ecology.adapters import native_account_capture as counter
    from tests.ecology.test_native_capture_bound import _unpriced

    state, bindings = _unpriced()
    checkpoint = state.native.native_checkpoint
    random_state = (version, *checkpoint.random_state[1:])
    state = replace(
        state,
        native=replace(
            state.native,
            native_checkpoint=replace(checkpoint, random_state=random_state),
        ),
    )
    counter._admitted_runtime()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("RNG metadata must use the same captured state")

    monkeypatch.setattr(native, "decode_native_state", forbidden)
    monkeypatch.setattr(native.NativeEcologyAccount, "snapshot", forbidden)
    bound = counter.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    assert bound.rng_state_version == (version if type(version) is int else None)


def test_native_bound_reports_unavailable_rng_version_without_guessing() -> None:
    from liq.evolution.ecology.adapters import native_account_capture as counter
    from tests.ecology.test_native_capture_bound import _unpriced

    state, bindings = _unpriced()
    state = replace(
        state,
        native=replace(
            state.native,
            native_checkpoint=replace(state.native.native_checkpoint, random_state=()),
        ),
    )
    bound = counter.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    assert bound.rng_state_version is None


def test_capture_port_declarations_do_not_require_native_or_storage_values() -> None:
    api = capture_api()
    assert tuple(inspect.signature(api.AccountSnapshotCapture.encoding).parameters) == (
        "self",
        "bound",
    )
    assert tuple(inspect.signature(api.SnapshotEncodingCredit.retain).parameters) == (
        "self",
        "payload",
    )
