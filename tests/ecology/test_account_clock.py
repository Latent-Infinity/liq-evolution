"""Original account clock shape and required native-wire contracts."""

from __future__ import annotations

from dataclasses import MISSING, fields, replace
from datetime import UTC, datetime
from typing import Literal, assert_never

import pytest

from liq.evolution.ecology import account_factory as factory
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters import native_account_codec as codec
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID
from liq.sim.continuation import ContinuationContext, SimulatorSession
from liq.sim.simulator import Simulator
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_native_account_metadata import _fresh_native_input


def _clock() -> factory.AccountClock:
    assert hasattr(factory, "AccountClock"), (
        "native continuation requires a captured original AccountClock, not a rebased cursor"
    )
    return factory.AccountClock(
        0, datetime(2026, 1, 1, tzinfo=UTC), None, None, "metadata-mapping", False
    )


def _saved() -> AccountSnapshot:
    _clock()
    bindings, simulator = _fresh_native_input()
    return native.NativeEcologyAccount.begin(
        bindings, fresh_simulator=simulator
    ).snapshot()


def _book_bindings(
    bindings: native.NativeAccountBindings, clock: factory.AccountClock
) -> native.NativeAccountBindings:
    return replace(
        bindings,
        owner_id=BOOK_ACCOUNT_ID,
        context=replace(bindings.context, owner_id=BOOK_ACCOUNT_ID),
        opening=replace(bindings.opening, agent=_accounts().member(BOOK_ACCOUNT_ID)),
        opening_clock=clock,
    )


def test_original_clock_requires_exactly_six_explicit_fields_without_defaults() -> None:
    # Given: only original construction metadata, no market record or financial stream.
    control = _clock()
    # When: the constructor's persistence fields are inspected.
    declared = fields(control)
    # Then: each required original field is explicit, never synthesized at restoration.
    assert tuple(f.name for f in declared) == (
        "initial_native_index",
        "first_period_start",
        "opened_as_of",
        "opening_decision_index",
        "mapping_identity",
        "opening_at_source_eof",
    )
    assert all(f.default is MISSING and f.default_factory is MISSING for f in declared)


@pytest.mark.parametrize("role", ["founder", "birth", "book", "eof"])
def test_original_clock_represents_role_shapes_without_creating_an_account(
    role: Literal["founder", "birth", "book", "eof"],
) -> None:
    # Given: pure metadata shapes, not genuine source/lifecycle acceptance.
    control = _clock()
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    # When: one admitted shape is represented explicitly.
    match role:
        case "founder":
            shaped = control
        case "birth":
            shaped = replace(
                control,
                initial_native_index=4,
                opened_as_of=stamp,
                opening_decision_index=3,
            )
        case "book":
            shaped = replace(control, initial_native_index=3, opening_decision_index=3)
        case "eof":
            shaped = replace(
                control,
                initial_native_index=4,
                first_period_start=None,
                opened_as_of=stamp,
                opening_decision_index=3,
                opening_at_source_eof=True,
            )
        case unreachable:
            assert_never(unreachable)
    # Then: metadata remains frozen and explicit; no constructor/source was called.
    assert shaped.mapping_identity == control.mapping_identity


@pytest.mark.parametrize(
    "field,value",
    [
        ("initial_native_index", True),
        ("initial_native_index", -1),
        ("initial_native_index", 2**63),
        ("opening_decision_index", True),
        ("opening_decision_index", -1),
        ("first_period_start", None),
        ("first_period_start", datetime(2026, 1, 1)),
        ("first_period_start", "not-a-clock"),
        ("opened_as_of", datetime(2026, 1, 1)),
        ("opened_as_of", datetime(2026, 1, 1, tzinfo=UTC)),
        ("mapping_identity", ""),
        ("mapping_identity", True),
        ("opening_at_source_eof", 1),
        ("opening_at_source_eof", True),
    ],
)
def test_original_clock_refuses_invalid_scalar_or_absence_metadata(
    field: str,
    value: bool | int | str | datetime | None,
) -> None:
    # Given: a valid pure clock, with only one metadata field contradicted.
    control = _clock()
    # When: the malformed value crosses its typed construction boundary.
    with pytest.raises(StateRefused, match="CLOCK"):
        replace(control, **{field: value})
    # Then: the accepted original value is unchanged.
    assert control.initial_native_index == 0 and control.opening_at_source_eof is False


@pytest.mark.parametrize("damage", [None, "wrong-type", 1])
def test_public_native_encoder_refuses_missing_or_wrong_clock_category(
    damage: str | int | None,
) -> None:
    # Given: an actual unpriced native snapshot and unchanged native payload.
    saved = _saved()
    assert saved.native_fragment is not None
    captured = native.decode_native_state(saved.native_fragment)
    assert hasattr(captured, "opening_clock"), (
        "native metadata omits the required original clock"
    )
    # When: the public writer receives a damaged declared clock field.
    with pytest.raises(StateRefused):
        native.encode_native_state(replace(captured, opening_clock=damage))
    # Then: valid control encoding retains its complete original bytes.
    assert native.encode_native_state(captured) == saved.native_fragment


@pytest.mark.parametrize("version", [1, 2])
def test_native_decoder_refuses_old_or_missing_required_clock_wire(
    version: int,
) -> None:
    # Given: actual unpriced native bytes, with only local schema metadata damaged.
    saved = _saved()
    assert saved.native_fragment is not None
    wire = codec._Wire.model_validate_json(saved.native_fragment)
    assert wire.version == 2, (
        "required original-clock metadata needs explicit local wire version2"
    )
    changed = codec._Wire(
        version=version,
        native_payload=wire.native_payload,
        metadata=replace(wire.metadata, schema_version=version),
    )
    payload = changed.model_dump_json(exclude={"metadata": {"opening_clock"}}).encode()
    # When: old or incomplete new metadata is decoded, no migration may invent a clock.
    with pytest.raises(StateRefused):
        native.decode_native_state(payload)


@pytest.mark.parametrize(
    "role", ["book_eof", "book_missing_index", "founder_birth_index"]
)
def test_native_creation_refuses_owner_role_before_constructing_session(
    role: Literal["book_eof", "book_missing_index", "founder_birth_index"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual unpriced constructor inputs and a count of public native session creation.
    _clock()
    bindings, simulator = _fresh_native_input()
    original, calls = SimulatorSession.begin, []

    def begin(
        cls: type[SimulatorSession],
        supplied: Simulator,
        context: ContinuationContext,
        *,
        next_bar_index: int = 0,
        next_bar_timestamp: datetime | None = None,
    ) -> SimulatorSession:
        calls.append(next_bar_index)
        return original(
            supplied,
            context,
            next_bar_index=next_bar_index,
            next_bar_timestamp=next_bar_timestamp,
        )

    monkeypatch.setattr(SimulatorSession, "begin", classmethod(begin))
    native.NativeEcologyAccount.begin(bindings, fresh_simulator=simulator)
    assert len(calls) == 1
    calls.clear()
    clock = bindings.opening_clock
    # When: role metadata is inconsistent even though all scalar fields are well-shaped.
    with pytest.raises(StateRefused):
        match role:
            case "founder_birth_index":
                invalid = replace(
                    bindings, opening_clock=replace(clock, opening_decision_index=0)
                )
            case "book_eof":
                clock = replace(
                    clock,
                    first_period_start=None,
                    opened_as_of=clock.first_period_start,
                    opening_decision_index=0,
                    opening_at_source_eof=True,
                )
                invalid = _book_bindings(bindings, clock)
            case "book_missing_index":
                invalid = _book_bindings(bindings, clock)
            case unreachable:
                assert_never(unreachable)
        native.NativeEcologyAccount.begin(invalid, fresh_simulator=simulator)
    # Then: refusal happened before the actual SDK session constructor.
    assert calls == []
