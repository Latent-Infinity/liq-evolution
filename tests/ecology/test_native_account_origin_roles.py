"""Native origin-role refusal using unpriced owner and continuation metadata."""

from dataclasses import replace
from typing import Literal, assert_never

import pytest

from liq.evolution.ecology.account_origin import (
    BookOrigin,
    DepartureOrigin,
    LearnedOrigin,
)
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters import native_account_bindings as bindings_api
from liq.evolution.ecology.adapters import native_account_state as state_api
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID, PositionTarget
from tests.ecology.test_account_clock import _book_bindings
from tests.ecology.test_native_account_metadata import _fresh_native_input


def _owner(
    *, book: bool
) -> tuple[native.NativeEcologyAccount, native.NativeAccountBindings]:
    bindings, simulator = _fresh_native_input()
    if book:
        bindings = _book_bindings(
            bindings, replace(bindings.opening_clock, opening_decision_index=0)
        )
    return native.NativeEcologyAccount.begin(
        bindings, fresh_simulator=simulator
    ), bindings


def _origin(bindings: native.NativeAccountBindings) -> BookOrigin | LearnedOrigin:
    stamp = bindings.first_period_start
    assert stamp is not None
    owner = bindings.owner_id
    if owner == BOOK_ACCOUNT_ID:
        return BookOrigin(0, stamp, 1, 0, owner, (("metadata-member", 3),))
    return LearnedOrigin(0, stamp, 1, 0, owner, 3)


@pytest.mark.parametrize(
    "damage", ["foreign", "member_book", "book_learned", "book_departure"]
)
def test_native_withdrawal_checks_supplied_owner_role_before_effects(
    damage: Literal["foreign", "member_book", "book_learned", "book_departure"],
) -> None:
    # Given: unpriced construction metadata, not a native book financial scenario.
    account, bindings = _owner(book=damage.startswith("book_"))
    control = _origin(bindings)
    account.queue_target(None, origin=control)
    before = account.snapshot()
    stamp = control.as_of
    match damage:
        case "foreign":
            invalid = LearnedOrigin(0, stamp, 1, 0, "foreign-member", 3)
        case "member_book":
            invalid = BookOrigin(
                0, stamp, 1, 0, bindings.owner_id, (("metadata-member", 3),)
            )
        case "book_learned":
            invalid = LearnedOrigin(0, stamp, 1, 0, BOOK_ACCOUNT_ID, 3)
        case "book_departure":
            invalid = DepartureOrigin(0, stamp, 1, 0, BOOK_ACCOUNT_ID, 3)
        case unreachable:
            assert_never(unreachable)
    # When: withdrawal supplies a coherent ID but the wrong legal origin role.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        account.queue_target(None, origin=invalid)
    # Then: refusal neither poisons nor mutates the actual unpriced account.
    assert account.snapshot() == before


@pytest.mark.parametrize("member", [BOOK_ACCOUNT_ID, 1])
def test_native_book_role_refuses_reserved_or_invalid_member_identity(
    member: str | int,
) -> None:
    # Given: a canonical pure book origin, without a price, fill or executed book.
    account, bindings = _owner(book=True)
    origin = _origin(bindings)
    assert isinstance(origin, BookOrigin)
    before = account.snapshot()
    # When: only the immutable member identity metadata is malformed.
    invalid = replace(origin, member_revisions=((member, 3),))
    with pytest.raises(StateRefused):
        account.queue_target(None, origin=invalid)
    # Then: a valid historical revision remains admissible without looking up current state.
    account.queue_target(None, origin=origin)
    assert account.snapshot() == before


@pytest.mark.parametrize("place", ["queued", "old", "replacement", "closing"])
def test_public_fragment_encoder_checks_retained_origin_roles(
    place: Literal["queued", "old", "replacement", "closing"],
) -> None:
    # Given: actual unpriced native bytes and pure unexecuted target metadata.
    account, bindings = _owner(book=place == "closing")
    saved = account.snapshot()
    assert saved.native_fragment is not None
    captured = native.decode_native_state(saved.native_fragment)
    origin = _origin(bindings)
    target = PositionTarget(bindings.owner_id, bindings.instrument, 0.0, origin.as_of)
    offered = state_api.OriginTarget(target, origin)
    if place == "closing":
        invalid = DepartureOrigin(0, origin.as_of, 1, 0, BOOK_ACCOUNT_ID, 3)
        damaged = replace(captured, lifecycle=state_api.Closing(invalid))
    else:
        invalid = BookOrigin(
            0, origin.as_of, 1, 0, bindings.owner_id, (("metadata-member", 3),)
        )
        changed = replace(offered, origin=invalid)
        match place:
            case "queued":
                damaged = replace(captured, queued_target=changed)
            case "old":
                damaged = replace(
                    captured,
                    queue_dispositions=(
                        state_api.QueueDisposition(
                            changed, None, 0, origin.as_of, "withdrawn"
                        ),
                    ),
                )
            case "replacement":
                damaged = replace(
                    captured,
                    queue_dispositions=(
                        state_api.QueueDisposition(
                            offered, changed, 0, origin.as_of, "superseded"
                        ),
                    ),
                )
            case unreachable:
                assert_never(unreachable)
    # When: the public fragment writer sees wrong-role metadata, with native bytes unchanged.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        native.encode_native_state(damaged)
    # Then: the valid original bytes still encode exactly; this is not full-history acceptance.
    assert native.encode_native_state(captured) == saved.native_fragment


def test_role_helper_keeps_historical_revisions_without_current_population_reads() -> (
    None
):
    # Given: only immutable provenance, no population snapshots or account market state.
    assert hasattr(bindings_api, "validate_owner_origin"), (
        "native boundaries need one shared role check"
    )
    account, bindings = _owner(book=False)
    origin = _origin(bindings)
    assert isinstance(origin, LearnedOrigin)
    # When: valid historical learned/departure revisions differ from a later current reading.
    bindings_api.validate_owner_origin(bindings.owner_id, origin)
    bindings_api.validate_owner_origin(
        bindings.owner_id, DepartureOrigin(0, origin.as_of, 1, 0, bindings.owner_id, 2)
    )
    # Then: the unpriced current account remains clean, with no manufactured current revision.
    assert account.snapshot().native_fragment is not None
