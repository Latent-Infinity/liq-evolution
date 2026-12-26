"""Closed software and schema admission before native serialization allocation."""

import importlib
import sysconfig
from dataclasses import replace
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Literal, assert_never

import msgspec
import pydantic
import pydantic_core
import pytest
from pydantic import BaseModel, computed_field

from liq.evolution.ecology.adapters import native_account_capture as api
from liq.evolution.ecology.adapters import native_account_capture_measure as traversal
from liq.evolution.ecology.adapters import native_account_capture_shape as shape
from liq.evolution.ecology.checkpoint_state import StateRefused
from tests.ecology.test_native_capture_bound import _unpriced

type RuntimeFault = Literal[
    "base-prefix-type",
    "base-prefix-relative",
    "base-prefix-missing",
    "base-prefix-empty",
    "library-digest",
    "missing-binary",
    "missing-origin",
    "binary-digest",
    "source-count",
]


@pytest.mark.parametrize(
    "fault",
    [
        "base-prefix-type",
        "base-prefix-relative",
        "base-prefix-missing",
        "base-prefix-empty",
        "library-digest",
        "missing-binary",
        "missing-origin",
        "binary-digest",
        "source-count",
    ],
)
def test_counter_rejects_unadmitted_runtime_before_traversal(
    fault: RuntimeFault,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, bindings = _unpriced()
    digest = api._binary_sha256
    find_spec, source_files = api.find_spec, api.serializer_source_files
    spec = find_spec("msgspec._core")
    assert spec is not None and spec.origin is not None
    binary = spec.origin

    def forbidden_read(path: str) -> str:
        raise AssertionError("runtime read preceded public base-prefix admission")

    api._admitted_runtime.cache_clear()
    try:
        with monkeypatch.context() as scope:
            match fault:
                case "base-prefix-type":
                    scope.setattr(api.sys, "base_prefix", None)
                    scope.setattr(api, "_binary_sha256", forbidden_read)
                case "base-prefix-relative":
                    scope.setattr(api.sys, "base_prefix", "relative")
                    scope.setattr(api, "_binary_sha256", forbidden_read)
                case "base-prefix-empty":
                    scope.setattr(api.sys, "base_prefix", "")
                    scope.setattr(api, "_binary_sha256", forbidden_read)
                case "base-prefix-missing":
                    scope.delattr(api.sys, "base_prefix", raising=False)
                    scope.setattr(api, "_binary_sha256", forbidden_read)
                case "library-digest":
                    scope.setattr(
                        api,
                        "_binary_sha256",
                        lambda path: (
                            "0" * 64
                            if Path(path).name == "libpython3.12.dylib"
                            else digest(path)
                        ),
                    )
                case "missing-binary":
                    scope.setattr(
                        api,
                        "find_spec",
                        lambda name: (
                            None if name == "msgspec._core" else find_spec(name)
                        ),
                    )
                case "missing-origin":
                    scope.setattr(
                        api,
                        "find_spec",
                        lambda name: (
                            ModuleSpec(name, loader=None)
                            if name == "msgspec._core"
                            else find_spec(name)
                        ),
                    )
                case "binary-digest":
                    scope.setattr(
                        api,
                        "_binary_sha256",
                        lambda path: "0" * 64 if path == binary else digest(path),
                    )
                case "source-count":
                    scope.setattr(
                        api, "serializer_source_files", lambda: source_files()[:-1]
                    )
                case unreachable:
                    assert_never(unreachable)
            with pytest.raises(StateRefused, match="PROVENANCE"):
                api.native_encoding_bound(state, fx_rates=bindings.fx_rates)
    finally:
        api._admitted_runtime.cache_clear()


@pytest.mark.parametrize("layer", ["local", "native", "checkpoint"])
def test_counter_refuses_unknown_schema_before_encoding_credit(layer: str) -> None:
    state, bindings = _unpriced()
    if layer == "local":
        damaged = replace(state, schema_version=3)
    elif layer == "native":
        damaged = replace(state, native=replace(state.native, schema_version=3))
    else:
        checkpoint = replace(state.native.native_checkpoint, schema_version=3)
        damaged = replace(
            state, native=replace(state.native, native_checkpoint=checkpoint)
        )
    with pytest.raises(StateRefused, match="PROFILE"):
        api.native_encoding_bound(damaged, fx_rates=bindings.fx_rates)


class _UnknownComputedMetadata(BaseModel):
    @computed_field
    @property
    def future_property(self) -> str:
        raise AssertionError("the unregistered computed getter was called")


def test_counter_refuses_unregistered_computed_field_declaration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, bindings = _unpriced()
    provider = type(state.native.native_checkpoint.provider_config)
    declared = _UnknownComputedMetadata.model_computed_fields["future_property"]
    monkeypatch.setitem(provider.model_computed_fields, "future_property", declared)
    with pytest.raises(StateRefused, match="STATE"):
        api.native_encoding_bound(state, fx_rates=bindings.fx_rates)


def test_counter_refuses_incomplete_independent_record_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reload actual program definitions; no fake module or record is installed.
    try:
        with monkeypatch.context() as scope:
            scope.setattr(shape, "EXPECTED_FIELDS", shape.EXPECTED_FIELDS[:-1])
            with pytest.raises(StateRefused, match="STATE"):
                importlib.reload(traversal)
    finally:
        importlib.reload(traversal)
        api._admitted_runtime.cache_clear()
    state, bindings = _unpriced()
    assert (
        api.native_encoding_bound(state, fx_rates=bindings.fx_rates).payload_bytes > 0
    )


def test_runtime_admission_uses_loaded_versions_without_distribution_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_distribution_read(name: str) -> str:
        raise AssertionError("distribution metadata was read during loaded admission")

    api._admitted_runtime.cache_clear()
    try:
        with monkeypatch.context() as scope:
            scope.setattr(api, "version", forbidden_distribution_read, raising=False)
            api._admitted_runtime()
    finally:
        api._admitted_runtime.cache_clear()


@pytest.mark.parametrize("package", ["msgspec", "pydantic", "pydantic_core"])
@pytest.mark.parametrize("fault", ["missing", "type", "value", "alias"])
def test_runtime_admission_refuses_unadmitted_loaded_package(
    package: str,
    fault: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = {"msgspec": msgspec, "pydantic": pydantic, "pydantic_core": pydantic_core}[
        package
    ]
    api._admitted_runtime.cache_clear()
    try:
        with monkeypatch.context() as scope:
            if fault == "missing":
                scope.delattr(module, "__version__", raising=False)
            elif fault == "type":
                scope.setattr(module, "__version__", 0, raising=False)
            elif fault == "value":
                scope.setattr(module, "__version__", "unsupported", raising=False)
            else:
                assert fault == "alias"
                scope.setitem(api.sys.modules, package, object())
            with pytest.raises(StateRefused, match="PROVENANCE"):
                api._admitted_runtime()
    finally:
        api._admitted_runtime.cache_clear()


def test_runtime_admission_uses_base_prefix_without_sysconfig_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_discovery(name: str) -> str:
        raise AssertionError("sysconfig discovery was entered during runtime admission")

    api._admitted_runtime.cache_clear()
    try:
        with monkeypatch.context() as scope:
            scope.setattr(sysconfig, "get_config_var", forbidden_discovery)
            api._admitted_runtime()
    finally:
        api._admitted_runtime.cache_clear()
