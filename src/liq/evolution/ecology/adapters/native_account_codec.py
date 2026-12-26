"""Strict local native fragment wire encoding and decoding."""

from __future__ import annotations

from dataclasses import replace

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import SchemaSerializer

from liq.evolution.ecology.account_snapshot_capture import AccountSnapshotCapture
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.sim.continuation import ContinuationError, SimulatorContinuation

from .native_account_capture import native_encoding_bound
from .native_account_state import NativeAccountMetadata, NativeEcologyAccountState
from .native_account_validation import (
    NativeRestoreBindings as NativeRestoreBindings,
)
from .native_account_validation import (
    _check_graph,
)
from .native_account_validation import (
    parent_identity as parent_identity,
)
from .native_account_validation import (
    validate_native_account as validate_native_account,
)


class _Wire(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False
    )
    version: int
    native_payload: str = Field(repr=False)
    metadata: NativeAccountMetadata = Field(repr=False)


def encode_native_state(
    state: NativeEcologyAccountState, *, capture: AccountSnapshotCapture | None = None
) -> bytes:
    """Encode declared local metadata plus the native producer's own opaque payload."""
    if capture is None:
        return _wire(state).model_dump_json().encode()
    bound = native_encoding_bound(state, fx_rates=None)
    with capture.encoding(bound) as credit:
        fragment = _captured_bytes(state)
        credit.retain(fragment)
        return fragment


def _wire(state: NativeEcologyAccountState) -> _Wire:
    _check_graph(state)
    observation = state.observation
    if observation is not None:
        observation = replace(observation, exposures=dict(observation.exposures))
    metadata = replace(state, observation=observation)
    return _Wire(
        version=2, native_payload=state.native.to_bytes().hex(), metadata=metadata
    )


def _captured_bytes(state: NativeEcologyAccountState) -> bytes:
    """Use the identical trusted schema/config with a fresh bounded1024-byte JSON hint.

    Caller owns actual encoding credit before entry. No persisted value or serializer
    flag changes, and the shared legacy serializer is never reset or replaced.
    """
    wire = _wire(state)
    constructor, args = _Wire.__pydantic_serializer__.__reduce__()
    if (
        constructor is not SchemaSerializer
        or len(args) != 2
        or args[0] is not _Wire.__pydantic_core_schema__
    ):
        raise StateRefused("STATE")
    return SchemaSerializer(args[0], config=args[1]).to_json(wire)


def _parse_wire(payload: bytes) -> _Wire:
    """Parse the fixed local envelope and refuse its unsupported version."""
    wire = _Wire.model_validate_json(payload)
    if type(wire.version) is not int or wire.version != 2:
        raise StateRefused("PROFILE")
    return wire


def _assemble_state(
    m: NativeAccountMetadata, native: SimulatorContinuation
) -> NativeEcologyAccountState:
    """Keep the explicit field-only local assembly separate from financial validation."""
    return NativeEcologyAccountState(
        schema_version=m.schema_version,
        profile=m.profile,
        run_id=m.run_id,
        owner_id=m.owner_id,
        instrument=m.instrument,
        opening_clock=m.opening_clock,
        valuation=m.valuation,
        observation=m.observation,
        queued_target=m.queued_target,
        links=m.links,
        live_parent_id=m.live_parent_id,
        next_parent_counter=m.next_parent_counter,
        next_native_fill_offset=m.next_native_fill_offset,
        next_native_rejection_offset=m.next_native_rejection_offset,
        next_native_retired_offset=m.next_native_retired_offset,
        next_ecology_outcome_offset=m.next_ecology_outcome_offset,
        next_ecology_state_offset=m.next_ecology_state_offset,
        queue_dispositions=m.queue_dispositions,
        lifecycle=m.lifecycle,
        admission_state=m.admission_state,
        poisoned=m.poisoned,
        native=native,
    )


def decode_native_state(payload: bytes) -> NativeEcologyAccountState:
    """Refuse malformed values without exposing the native financial payload."""
    try:
        wire = _parse_wire(payload)
        m = wire.metadata
        native = SimulatorContinuation.from_bytes(bytes.fromhex(wire.native_payload))
        state = _assemble_state(m, native)
        _check_graph(state)
        return state
    except StateRefused:
        raise
    except (ValidationError, ContinuationError, ValueError, ArithmeticError):
        raise StateRefused("STATE") from None
