"""Connected slot admission and dispatch with financial implementation held."""

from types import SimpleNamespace

import pytest

from liq.evolution.ecology.checkpoint_state import StateRefused

from . import population_decoded_restore_cases as cases

held = cases.held


def test_optional_capability_preserves_original_five_operation_protocol():
    cases.optional_capability_preserves_original_five_operation_protocol()


@pytest.mark.parametrize("book", [True, False])
def test_actual_slots_and_rebind_borrow_each_member_then_book_identity(held, book):
    if not book:
        held.saved.book = None
        held.held.pop(cases.BOOK_ACCOUNT_ID)
        held.clocks.pop(cases.BOOK_ACCOUNT_ID)
    supplied = cases.immutable_map(held)
    held.slots(decoded_states=supplied)
    assert not held.events
    members = (*held.members, *((held.book,) if book else ()))
    for member in members:
        result = held.rebind(member, decoded_states=supplied)
        assert result is held.returned[-1]
        opening, preflight, suffix = held.events[-3:]
        assert opening == ("opening", member.agent_id)
        assert preflight == (
            "preflight",
            held.openings[member.agent_id],
            held.clocks[member.agent_id],
        )
        assert suffix == (
            "suffix",
            member,
            held.held[member.agent_id],
            held.openings[member.agent_id],
            held.bindings,
        )
    assert len(held.returned) == len(members)
    assert "decode" not in [x[0] for x in held.events]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "OWNER"),
        ("extra", "OWNER"),
        ("reordered", "OWNER"),
        ("missing-book", "OWNER"),
        ("extra-book", "OWNER"),
        ("empty", "OWNER"),
        ("blank", "OWNER"),
        ("nonstr", "OWNER"),
        ("subclass-key", "OWNER"),
        ("none", "PROFILE"),
        ("fragment", "PROFILE"),
        ("normalized", "PROFILE"),
        ("no-native", "PROFILE"),
        ("no-clocks", "PROVENANCE"),
        ("legacy", "PROFILE"),
        ("bad-book-owner", "OWNER"),
        ("bad-book-instrument", "OWNER"),
        ("duplicate-member", "OWNER"),
        ("book-member", "OWNER"),
        ("empty-members", "OWNER"),
        ("member-order", "OWNER"),
        ("member-key", "OWNER"),
        ("book-fragment", "PROFILE"),
        ("book-none", "PROFILE"),
        ("book-profile", "PROFILE"),
        ("missing-clock", "PROVENANCE"),
        ("extra-clock", "PROVENANCE"),
    ],
)
def test_actual_metadata_preflight_refuses_before_any_opening_or_restore(
    held, fault, reason
):
    supplied = held.held.copy()
    changes = {"decoded_states": supplied}
    if fault in ("missing", "missing-book"):
        supplied.pop("closed" if fault == "missing" else cases.BOOK_ACCOUNT_ID)
    elif fault == "extra":
        supplied["foreign"] = object()
    elif fault == "reordered":
        changes["decoded_states"] = dict(reversed(tuple(supplied.items())))
    elif fault == "extra-book":
        held.saved.book = None
        held.clocks.pop(cases.BOOK_ACCOUNT_ID)
    elif fault == "empty":
        supplied.clear()
    elif fault in ("blank", "nonstr", "subclass-key"):

        class Key(str):
            pass

        key = {"blank": "", "nonstr": 1, "subclass-key": Key("active")}[fault]
        supplied.pop("active")
        changes["decoded_states"] = {key: object(), **supplied}
    elif fault == "none":
        supplied["closing"] = None
    elif fault == "fragment":
        held.members[1].native_fragment = None
    elif fault == "normalized":
        held.members[1].accounting_profile = "normalized_c03"
    elif fault == "no-native":
        changes["native"] = None
    elif fault == "no-clocks":
        changes["opening_clocks"] = None
    elif fault == "legacy":
        changes["native"] = SimpleNamespace(factory=cases.Legacy())
    elif fault == "bad-book-owner":
        held.book.agent_id = "foreign-book"
    elif fault == "bad-book-instrument":
        held.book.instrument = "foreign-instrument"
    elif fault == "empty-members":
        held.saved.members = ()
    elif fault == "member-order":
        held.saved.members = tuple(reversed(held.members))
    elif fault == "member-key":
        held.members[0].agent_id = ""
    elif fault == "book-fragment":
        held.book.native_fragment = None
    elif fault == "book-none":
        supplied[cases.BOOK_ACCOUNT_ID] = None
    elif fault == "book-profile":
        held.book.accounting_profile = "normalized_c03"
    elif fault == "missing-clock":
        held.clocks.pop("closed")
    elif fault == "extra-clock":
        held.clocks["foreign"] = object()
    elif fault == "duplicate-member":
        held.saved.members = (held.members[0], held.members[0])
    else:
        held.saved.members = (*held.members, held.book)
    with pytest.raises(StateRefused, match=reason):
        held.slots(**changes)
    assert not held.events


@pytest.mark.parametrize("route", ["legacy", "normalized"])
def test_no_map_retains_original_public_and_normalized_ports(held, route):
    native = SimpleNamespace(factory=cases.Legacy()) if route == "legacy" else None
    result = held.rebind(
        held.members[0],
        native=native,
        decoded_states=None,
        opening_clocks=held.clocks if native else None,
    )
    assert result is not None
    event = held.events[-1]
    opening = held.openings["active"]
    if native:
        assert event == (
            "legacy",
            native.factory,
            held.members[0],
            opening,
            held.clocks["active"],
        )
    else:
        assert event == (
            "normalized",
            held.members[0],
            {
                "agent": opening.agent,
                "sizer": held.owner.sizer,
                "simulator": held.owner.simulator,
                "step": held.owner.step,
                "log": held.owner.log,
            },
        )


@pytest.mark.parametrize("fault", ["fragment", "wrong-type", "subclass"])
def test_actual_factory_bridge_preflights_then_refuses_without_suffix(held, fault):
    state = held.decoded
    if fault == "fragment":
        held.members[0].native_fragment = None
    elif fault == "wrong-type":
        state = object()
    else:

        class Derived(cases.NativeEcologyAccountState):
            pass

        state = object.__new__(Derived)
    operation = getattr(held.selected, "restore_decoded", None)
    assert callable(operation), "missing actual factory decoded bridge"
    with pytest.raises(StateRefused, match="PROFILE"):
        operation(held.members[0], state, opening=object(), clock=object())
    assert [x[0] for x in held.events] == ["preflight"]


@pytest.mark.parametrize("stage", ["opening", "preflight", "suffix"])
@pytest.mark.parametrize("index", [0, 1, 3])
@pytest.mark.parametrize("error_type", [RuntimeError, cases.Cancelled])
def test_failure_and_cancellation_propagate_without_retry_at_first_later_or_book(
    held, stage, index, error_type
):
    error = error_type("owned technical failure")
    cause, context = RuntimeError("owned cause"), RuntimeError("owned context")
    error.__cause__, error.__context__ = cause, context
    members = (*held.members, held.book)
    for member in members[:index]:
        held.rebind(member)
    before = len(held.events)
    held.failures[stage] = error
    with pytest.raises(error_type) as caught:
        held.rebind(members[index])
    assert caught.value is error
    assert error.__cause__ is cause and error.__context__ is context
    assert [x[0] for x in held.events[before:]] == ["opening", "preflight", "suffix"][
        : ["opening", "preflight", "suffix"].index(stage) + 1
    ]
    assert len(held.returned) == index


def test_original_public_restore_still_preflights_then_decodes_once(held):
    opening, clock = object(), object()
    result = held.selected.restore(held.members[0], opening=opening, clock=clock)
    assert result is held.returned[-1]
    assert held.events == [
        ("preflight", opening, clock),
        ("decode", held.members[0].native_fragment),
        ("suffix", held.members[0], held.decoded, opening, held.bindings),
    ]


def test_restored_actual_call_graph_preflights_before_allocation_and_shares_member_book_helper():
    cases.restored_actual_call_graph_preflights_before_allocation_and_shares_member_book_helper()


@pytest.mark.parametrize("stage", ["preflight", "decode", "suffix", "fragment"])
@pytest.mark.parametrize("error_type", [RuntimeError, cases.Cancelled])
def test_public_restore_errors_preserve_original_order_and_identity(
    held, stage, error_type
):
    if stage == "fragment":
        held.members[0].native_fragment = None
        error = None
    else:
        error = error_type("owned technical failure")
        held.failures[stage] = error
    with pytest.raises(StateRefused if error is None else error_type) as caught:
        held.selected.restore(held.members[0], opening=object(), clock=object())
    if error is not None:
        assert caught.value is error
    else:
        assert caught.value.args == ("PROFILE",)
    expected = (
        ["preflight"]
        if stage == "fragment"
        else ["preflight", "decode", "suffix"][
            : ["preflight", "decode", "suffix"].index(stage) + 1
        ]
    )
    assert [x[0] for x in held.events] == expected


def test_reviewed_core_factory_source_profile_identity():
    cases.require_reviewed_factory_source_identity()


def test_rebind_guard_never_falls_back_to_legacy_when_map_is_supplied(held):
    with pytest.raises(StateRefused, match="PROFILE"):
        held.rebind(held.members[0], native=SimpleNamespace(factory=cases.Legacy()))
    assert held.events == [("opening", "active")]
