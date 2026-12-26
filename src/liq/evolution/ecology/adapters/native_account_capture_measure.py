"""Exact-type native/local serializer traversal, including Core model-hook routes."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path, PosixPath, WindowsPath
from types import MappingProxyType
from typing import Final, Literal, get_type_hints
from uuid import UUID, uuid5

from msgspec import _utils as msgspec_utils
from pydantic import BaseModel

import liq.core as core
from liq.core import enums as core_enums
from liq.core.enums import AssetClass, Currency, OrderSide, OrderType, TimeInForce
from liq.evolution.ecology import account_factory as factory
from liq.evolution.ecology import account_origin as origin
from liq.evolution.ecology import types as ecology
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.adapters.native_account_bindings import parent_identity
from liq.evolution.ecology.adapters.native_account_capture_shape import (
    EXPECTED_FIELDS,
    check_hint,
)
from liq.evolution.ecology.adapters.native_account_capture_size import (
    _join,
    _scalar,
    _Size,
    _text,
)
from liq.evolution.ecology.adapters.native_account_validation import (
    validate_native_account,
)
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.sim import accounting, brackets, checkpoint, config, simulator
from liq.sim import continuation_codec as native_codec
from liq.sim import continuation_context as nc
from liq.sim import continuation_orders as native_orders
from liq.sim import continuation_state as ns
from liq.sim import continuation_validation as native_validation
from liq.sim import execution as native_execution

_RECORD_TYPES: Final = (
    ns.ContinuationCursor,
    ns.ExecutionSlice,
    ns.OutstandingOrder,
    ns.RetiredOrder,
    ns.PendingOrder,
    ns.AllocatedIdentity,
    ns.InputFillIdentity,
    ns.SimulatorContinuation,
    nc.ContinuationContext,
    checkpoint.SimulationCheckpoint,
    accounting.PositionLot,
    accounting.SettlementEntry,
    accounting.PositionRecord,
    accounting.AccountState,
    brackets.BracketState,
    simulator.RejectedOrder,
    config.CalibrationConfig,
    config.EVThresholdConfig,
    config.FundingConfig,
    config.SlippageReportingConfig,
    config.RiskCapsConfig,
    config.SimulatorConfig,
    config.ProviderConfig,
    core.PortfolioState,
    core.Position,
    core.OrderRequest,
    core.Fill,
    st.UnmarkedFlat,
    st.MarkedClose,
    st.Closing,
    st.Closed,
    st.QueueDisposition,
    st.TwoChildProbe,
    st.ExecutionLink,
    st.NativeAccountMetadata,
    origin.LearnedOrigin,
    origin.BookOrigin,
    origin.DepartureOrigin,
    origin.OriginTarget,
    factory.AccountClock,
    ecology.PositionTarget,
    ecology.AccountState,
    st.Active,
    st.ProductionWhole,
    st.NativeEcologyAccountState,
)
if len(_RECORD_TYPES) != len(EXPECTED_FIELDS):
    raise StateRefused("STATE")
_SCHEMAS: Final = dict(zip(_RECORD_TYPES, EXPECTED_FIELDS, strict=True))
type _Mode = Literal["native", "json", "python", "local"]
_SCALARS: Final = (
    type(None),
    bool,
    int,
    float,
    str,
    Decimal,
    datetime,
    UUID,
    PosixPath,
    WindowsPath,
    AssetClass,
    Currency,
    OrderSide,
    OrderType,
    TimeInForce,
    config.FillPolicy,
    nc.ExecutionProfile,
)


def _record[T](value: T, mode: _Mode, ancestors: frozenset[int]) -> _Size:
    expected = _SCHEMAS.get(type(value))
    if expected is None:
        raise StateRefused("STATE")
    if isinstance(value, BaseModel):
        actual = tuple(type(value).model_fields)
    else:
        if not is_dataclass(value) or isinstance(value, type):
            raise StateRefused("STATE")
        actual = tuple(field.name for field in fields(value))
    if actual != expected:
        raise StateRefused("STATE")
    if isinstance(value, BaseModel) and type(value).model_computed_fields:
        raise StateRefused("STATE")
    hints = (
        {name: field.annotation for name, field in type(value).model_fields.items()}
        if isinstance(value, BaseModel)
        else get_type_hints(type(value))
    )
    names = actual[:-1] if type(value) is st.NativeEcologyAccountState else actual

    def parts() -> Iterable[_Size]:
        for name in names:
            child = getattr(value, name)
            check_hint(
                hints[name],
                child,
                rng=type(value) is checkpoint.SimulationCheckpoint
                and name == "random_state",
            )
            yield _text(name)
            child_mode: _Mode = mode
            if isinstance(value, BaseModel):
                child_mode = "json"
            if type(value) is core.PortfolioState and name == "pending_orders":
                child_mode = "python"
            yield measure(child, child_mode, ancestors)

    measured = _join(parts())
    return replace(
        measured,
        hook_peak=max(measured.hook_peak, measured.string_storage)
        if isinstance(value, BaseModel)
        else measured.hook_peak,
        request_ascii=max(measured.request_ascii, measured.ascii_json)
        if type(value) is core.OrderRequest
        else measured.request_ascii,
        request_storage=max(measured.request_storage, measured.string_storage)
        if type(value) is core.OrderRequest
        else measured.request_storage,
        sort_peak=measured.sort_peak
        + (8 + 24 * len(names) if isinstance(value, BaseModel) else 0),
    )


def measure[T](value: T, mode: _Mode, ancestors: frozenset[int]) -> _Size:
    if (
        type(value) not in _SCALARS
        and type(value) not in _SCHEMAS
        and (type(value) not in (tuple, list, dict, MappingProxyType))
    ):
        raise StateRefused("STATE")
    if id(value) in ancestors:
        raise StateRefused("STATE")
    nested = ancestors | {id(value)}
    if type(value) in _SCHEMAS:
        return _record(value, mode, nested)
    match value:
        case (
            None
            | bool()
            | int()
            | float()
            | str()
            | Decimal()
            | datetime()
            | UUID()
            | Path()
        ):
            return _scalar(value, mode)
        case Mapping():

            def parts() -> Iterable[_Size]:
                for key, child in value.items():
                    if type(key) is not str:
                        raise StateRefused("STATE")
                    yield _text(key)
                    yield measure(child, mode, nested)

            result = _join(parts())
            return replace(
                result,
                sort_peak=result.sort_peak + (8 + 24 * len(value) if value else 0),
            )
        case Sequence():
            return _join(measure(child, mode, nested) for child in value)
        case _:
            raise StateRefused("STATE")


def serializer_source_files() -> tuple[str, ...]:
    """Admit fixed upstream program sources once; never dispatch on payload names."""
    # These closed StrEnums must retain the counted builtin string behavior.
    if any(
        kind.__str__ is not str.__str__
        for kind in (
            AssetClass,
            Currency,
            OrderSide,
            OrderType,
            TimeInForce,
            config.FillPolicy,
            nc.ExecutionProfile,
        )
    ):
        raise StateRefused("PROVENANCE")
    return (
        BaseModel.model_dump.__code__.co_filename,
        core.PortfolioState.serialize_orders.__code__.co_filename,
        core.Position.serialize_decimal.__code__.co_filename,
        core.OrderRequest.serialize_decimal.__code__.co_filename,
        core.Fill.serialize_decimal.__code__.co_filename,
        st._decimal_schema.__code__.co_filename,
        native_codec._encode_model.__code__.co_filename,
        nc._configuration_fingerprint.__code__.co_filename,
        native_validation._validate.__code__.co_filename,
        native_orders._order_graph.__code__.co_filename,
        origin.origin_identity.__code__.co_filename,
        parent_identity.__code__.co_filename,
        validate_native_account.__code__.co_filename,
        json.dumps.__code__.co_filename,
        json.JSONEncoder.iterencode.__code__.co_filename,
        Path.__str__.__code__.co_filename,
        uuid5.__code__.co_filename,
        ns.__file__,
        checkpoint.__file__,
        accounting.__file__,
        brackets.__file__,
        simulator.__file__,
        config.__file__,
        factory.__file__,
        ecology.__file__,
        core_enums.__file__,
        native_execution.__file__,
        nc._configuration_projection.__code__.co_filename,
        msgspec_utils.get_dataclass_info.__code__.co_filename,
    )
