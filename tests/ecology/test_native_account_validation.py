"""A native account snapshot restores whole, or is refused for what it contradicts.

Nothing here is market data: the rig prices declared constant bars. Each refusal
alters exactly one thing about a snapshot the native session genuinely produced.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from liq.evolution.ecology.account_factory import AccountClock
from liq.evolution.ecology.adapters import native_account_codec as codec
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.adapters.native_account import NativeEcologyAccount
from liq.evolution.ecology.adapters.native_account_bindings import (
    validate_clock_context,
    validate_origin_graph,
    validate_owner_origin,
    validate_probe_binding,
)
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID
from tests.ecology.native_rig import IDENTITY, INSTRUMENT, START, Rig

type Held = tuple[AccountSnapshot, st.NativeEcologyAccountState]


def _refused(code: str):  # noqa: ANN202
    return pytest.raises(StateRefused, match=f"^{code}$")


def _hold(rig: Rig) -> Held:
    saved = rig.account.snapshot()
    assert saved.native_fragment is not None
    return saved, codec.decode_native_state(saved.native_fragment)


def _fresh() -> tuple[Rig, Held]:
    rig = Rig()
    return rig, _hold(rig)


def _marked() -> tuple[Rig, Held]:
    """A filled whole parent, then a held bar: a marked close and one retired link."""
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1)
    rig.go(2)
    return rig, _hold(rig)


def _probed() -> tuple[Rig, Held]:
    """The first half filled and the residual still outstanding."""
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1, admission=st.FirstHalf())
    rig.go(2)
    return rig, _hold(rig)


def _restore(rig: Rig, saved: AccountSnapshot) -> NativeEcologyAccount:
    opening = rig.bindings.opening
    return NativeEcologyAccount.restored(
        saved,
        agent=opening.agent,
        sizer=opening.sizer,
        simulator=rig.bindings.cost_presentation,
        step=opening.step,
        native_bindings=rig.bindings,
    )


@pytest.mark.parametrize("build", [_fresh, _marked, _probed])
def test_a_genuine_snapshot_restores_to_the_identical_snapshot(
    build: Callable[[], tuple[Rig, Held]],
) -> None:
    rig, (saved, _) = build()
    assert _restore(rig, saved).snapshot() == saved


def test_a_restored_account_keeps_its_live_parent_and_admission() -> None:
    rig, (saved, _) = _probed()
    restored = _restore(rig, saved)
    assert restored._live_parent == rig.account._live_parent
    assert (
        restored._admission
        == rig.account._admission
        == st.TwoChildProbe(0, "first-filled")
    )
    rest = restored.advance(rig.point(3, admission=st.RemainingHalf()))
    assert rest.updated_links[0].disposition == "filled"


def test_an_unobserved_account_snapshots_with_no_observation() -> None:
    _, (saved, state) = _fresh()
    assert state.observation is None
    assert saved.states == ()


def _validate(rig: Rig, held: Held, **changes: object) -> None:
    saved, state = held
    codec.validate_native_account(
        replace(saved, **{k: v for k, v in changes.items() if k in _SAVED}),
        replace(state, **{k: v for k, v in changes.items() if k not in _SAVED}),
        rig.bindings,
    )


_SAVED = {
    "states",
    "fills",
    "pending",
    "equity",
    "held",
    "charged",
    "accounting_profile",
}


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"accounting_profile": "other"}, "PROVENANCE"),
        ({"next_ecology_outcome_offset": 5}, "PROVENANCE"),
        ({"next_ecology_state_offset": 5}, "PROVENANCE"),
        ({"owner_id": "someone-else"}, "PROVENANCE"),
        ({"instrument": "OTHER"}, "OWNER"),
    ],
)
def test_a_snapshot_contradicting_its_own_profile_or_offsets_is_provenance(
    change: dict[str, object], code: str
) -> None:
    rig, held = _marked()
    with _refused(code):
        _validate(rig, held, **change)


def test_a_pending_target_must_be_the_queued_one() -> None:
    rig, held = _marked()
    target = rig.target(2, 0.25)
    with _refused("OWNER"):
        _validate(rig, held, pending=target)


@pytest.mark.parametrize("which", ["begin", "end", "requested"])
def test_a_links_published_outcomes_must_lie_in_the_history_and_match(
    which: str,
) -> None:
    rig, (saved, state) = _marked()
    (link,) = state.links
    match which:
        case "begin":
            changed = replace(link, ecology_outcome_begin=9, ecology_outcome_end=9)
        case "end":
            changed = replace(link, ecology_outcome_end=9)
        case _:
            target = replace(link.origin_target.target, target_exposure=0.75)
            changed = link
            saved = replace(
                saved,
                fills=(
                    replace(saved.fills[0], requested_exposure=target.target_exposure),
                ),
            )
    with _refused("STATE"):
        codec.validate_native_account(
            saved, replace(state, links=(changed,)), rig.bindings
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: replace(s.valuation, account_unit_mark=Decimal("1")),
        lambda s: replace(s.valuation, fx_identity="0" * 64),
        lambda s: replace(s.valuation, native_index=s.valuation.native_index + 1),
        lambda s: replace(s.valuation, period_start=START),
        lambda s: replace(s.valuation, raw_close=Decimal("77")),
    ],
    ids=["unit mark", "fx identity", "native index", "period start", "raw close"],
)
def test_a_marked_close_must_be_the_actual_native_closing_value(
    mutate: Callable[[st.NativeEcologyAccountState], st.MarkedClose],
) -> None:
    rig, held = _marked()
    with _refused("STATE"):
        _validate(rig, held, valuation=mutate(held[1]))


def test_a_marked_close_needs_its_observation_and_a_native_history() -> None:
    rig, (saved, state) = _marked()
    with _refused("STATE"):
        _validate(rig, (saved, state), observation=None)
    with _refused("PROVENANCE"):
        _validate(rig, (saved, state), states=())
    other = replace(saved.states[-1], equity=saved.states[-1].equity + 1)
    with _refused("STATE"):
        _validate(rig, (saved, state), states=(*saved.states[:-1], other))


def test_an_unmarked_account_must_still_be_the_untouched_opening() -> None:
    rig, (saved, state) = _fresh()
    _validate(rig, (saved, state))
    with _refused("STATE"):
        _validate(rig, (saved, state), valuation=st.UnmarkedFlat(START))
    observed = _marked()[1][1].observation
    with _refused("STATE"):
        _validate(rig, (saved, state), observation=observed)
    traded = _marked()[1][1].native
    with _refused("STATE"):
        _validate(rig, (saved, state), native=traded)


def test_an_unmarked_valuation_over_a_traded_native_is_refused() -> None:
    rig, (saved, state) = _marked()
    with _refused("STATE"):
        _validate(rig, (saved, state), valuation=st.UnmarkedFlat(None))


def test_a_closed_lifecycle_needs_a_flat_native_and_the_closing_stamp() -> None:
    rig, (saved, state) = _marked()
    with _refused("STATE"):
        _validate(rig, (saved, state), lifecycle=st.Closed(0, START))
    rig.account.close(rig.account.states[-1].as_of, origin=rig.origin(2, "departure"))
    rig.go(3)
    closed_saved, closed = _hold(rig)
    assert isinstance(closed.lifecycle, st.Closed)
    assert _restore(rig, closed_saved).snapshot() == closed_saved
    with _refused("STATE"):
        _validate(rig, (closed_saved, closed), lifecycle=st.Closed(9, START))
    with _refused("OWNER"):
        _validate(
            rig,
            (closed_saved, closed),
            queued_target=state.queued_target or closed.links[0].origin_target,
        )


@pytest.mark.parametrize(
    ("which", "code"),
    [
        ("parent", "STATE"),
        ("owner", "OWNER"),
        ("disposition", "STATE"),
        ("ordinal", "STATE"),
    ],
)
def test_every_link_must_match_the_native_parent_it_names(
    which: str, code: str
) -> None:
    rig, (saved, state) = _marked()
    (link,) = state.links
    match which:
        case "parent":
            changed = replace(link, native_parent_id=UUID(int=3))
        case "owner":
            other = replace(link.origin_target.target, instrument="OTHER")
            changed = replace(
                link, origin_target=replace(link.origin_target, target=other)
            )
        case "disposition":
            changed = replace(link, disposition="outstanding", retirement_reason=None)
        case _:
            changed = replace(link, parent_counter=4)
    with _refused(code):
        codec.validate_native_account(
            saved, replace(state, links=(changed,)), rig.bindings
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda link: replace(link, original_quantity=link.original_quantity + 1),
        lambda link: replace(link, original_native_origin_index=5),
        lambda link: replace(link, fill_ids=(UUID(int=1),)),
        lambda link: replace(link, child_ids=(UUID(int=1),)),
        lambda link: replace(link, native_fill_begin=1, native_fill_end=2),
        lambda link: replace(link, native_fill_end=0),
    ],
    ids=[
        "quantity",
        "origin index",
        "fill ids",
        "child ids",
        "fill window",
        "fill window ids",
    ],
)
def test_a_links_quantities_children_and_fills_must_be_the_natives(
    mutate: Callable[[st.ExecutionLink], st.ExecutionLink],
) -> None:
    rig, (saved, state) = _marked()
    with _refused("STATE"):
        codec.validate_native_account(
            saved, replace(state, links=(mutate(state.links[0]),)), rig.bindings
        )


def test_the_link_count_and_live_parent_must_match_the_native_session() -> None:
    rig, (saved, state) = _marked()
    with _refused("STATE"):
        _validate(rig, (saved, state), next_parent_counter=3)
    with _refused("STATE"):
        _validate(rig, (saved, state), live_parent_id=state.links[0].native_parent_id)
    rig, (saved, state) = _probed()
    with _refused("STATE"):
        _validate(rig, (saved, state), live_parent_id=None)


def test_a_retired_parent_must_be_filled_or_cancelled() -> None:
    rig, (saved, state) = _marked()
    (retired,) = state.native.retired_orders
    odd = replace(retired, disposition="rejected")
    native = replace(state.native, retired_orders=(odd,))
    link = replace(state.links[0], disposition="rejected")
    with _refused("STATE"):
        codec.validate_native_account(
            saved, replace(state, native=native, links=(link,)), rig.bindings
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: replace(s.admission_state, phase="complete"),
        lambda s: replace(s.admission_state, parent_counter=2),
        lambda s: st.ProductionWhole(),
    ],
    ids=["phase", "counter", "whole over a sliced parent"],
)
def test_a_probe_must_agree_with_the_native_child_history(
    mutate: Callable[[st.NativeEcologyAccountState], st.TwoChildProbe],
) -> None:
    rig, (saved, state) = _probed()
    with _refused("PROVENANCE"):
        _validate(rig, (saved, state), admission_state=mutate(state))


def test_a_probe_over_a_whole_parent_is_provenance() -> None:
    rig, (saved, state) = _marked()
    with _refused("PROVENANCE"):
        _validate(rig, (saved, state), admission_state=st.TwoChildProbe(0, "complete"))


def test_a_completed_probe_needs_both_children_and_a_filled_link() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1, admission=st.FirstHalf())
    rig.go(2, admission=st.RemainingHalf())
    saved, state = _hold(rig)
    assert state.admission_state == st.TwoChildProbe(0, "complete")
    assert _restore(rig, saved).snapshot() == saved
    link = replace(state.links[0], disposition="outstanding")
    with _refused("PROVENANCE"):
        codec.validate_native_account(
            saved, replace(state, links=(link,)), rig.bindings
        )


def test_probe_binding_refuses_children_that_are_not_the_declared_halves() -> None:
    rig, (_, state) = _probed()
    native = state.native
    parents = {o.order.client_order_id: o for o in (*native.outstanding,)}
    link = state.links[0]
    (parent,) = parents.values()
    first = parent.children[0]
    cases = {
        "quantity": replace(
            parent,
            children=(
                replace(
                    first,
                    request=first.request.model_copy(
                        update={"quantity": first.request.quantity + 1}
                    ),
                ),
            ),
        ),
        "unsliced": replace(parent, sliced=False),
        "no children": replace(parent, children=()),
    }
    for name, changed in cases.items():
        with _refused("PROVENANCE"):
            (
                validate_probe_binding(
                    state.admission_state, state.links, {link.native_parent_id: changed}
                ),
                name,
            )
    with _refused("PROVENANCE"):
        validate_probe_binding(state.admission_state, (), {})
    with _refused("PROVENANCE"):
        validate_probe_binding(st.TwoChildProbe(1, "first-filled"), state.links, {})
    other = replace(parent, order=parent.order)
    with _refused("PROVENANCE"):
        validate_probe_binding(
            state.admission_state,
            state.links,
            {link.native_parent_id: parent, UUID(int=9): replace(other, sliced=True)},
        )


def test_probe_binding_refuses_a_second_child_that_is_not_the_remainder() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1, admission=st.FirstHalf())
    rig.account.advance(rig.point(2, admission=st.RemainingHalf()))
    session_state = rig.account._session.snapshot()
    (parent,) = (*session_state.retired_orders,)
    order = parent.order
    first, second = order.children
    link = rig.account._links[0]
    ok = {link.native_parent_id: order}
    validate_probe_binding(st.TwoChildProbe(0, "complete"), (link,), ok)
    for changed in (
        replace(order, children=(replace(first, executed_quantity=Decimal(0)), second)),
        replace(
            order,
            children=(
                first,
                replace(
                    second,
                    request=second.request.model_copy(update={"quantity": Decimal(1)}),
                ),
            ),
        ),
    ):
        with _refused("PROVENANCE"):
            validate_probe_binding(
                st.TwoChildProbe(0, "complete"),
                (link,),
                {link.native_parent_id: changed},
            )
    with _refused("PROVENANCE"):
        validate_probe_binding(
            st.TwoChildProbe(0, "complete"),
            (replace(link, disposition="outstanding"),),
            ok,
        )
    with _refused("PROVENANCE"):
        validate_probe_binding(
            st.TwoChildProbe(0, "complete"),
            (link,),
            {link.native_parent_id: replace(order, children=(first,))},
        )


def test_the_opening_clock_must_be_the_one_bound_and_the_natives() -> None:
    rig, (saved, state) = _marked()
    other = SimpleNamespace(
        opening_clock=replace(rig.bindings.opening_clock, mapping_identity="9" * 64),
        opening=rig.bindings.opening,
        context=rig.bindings.context,
        cost_presentation=rig.bindings.cost_presentation,
        fx_rates=rig.bindings.fx_rates,
    )
    with _refused("PROVENANCE"):
        codec.validate_native_account(saved, state, other)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: replace(c, initial_native_index=3),
        lambda c: replace(c, first_period_start=START + timedelta(hours=1)),
    ],
    ids=["index", "first start"],
)
def test_a_history_must_begin_where_the_original_clock_says(
    mutate: Callable[[AccountClock], AccountClock],
) -> None:
    rig, (saved, state) = _marked()
    clock = mutate(state.opening_clock)
    binding = replace(rig.bindings, opening_clock=clock) if False else None
    assert binding is None
    changed = SimpleNamespace(
        opening_clock=clock,
        opening=rig.bindings.opening,
        context=rig.bindings.context,
        cost_presentation=rig.bindings.cost_presentation,
        fx_rates=rig.bindings.fx_rates,
    )
    with _refused("CLOCK"):
        codec.validate_native_account(
            saved,
            replace(state, opening_clock=clock),
            changed,  # type: ignore[arg-type]
        )


def test_an_unadvanced_native_must_sit_at_the_clocks_first_period() -> None:
    rig, (saved, state) = _fresh()
    clock = replace(state.opening_clock, first_period_start=START + timedelta(hours=1))
    changed = SimpleNamespace(
        opening_clock=clock,
        opening=rig.bindings.opening,
        context=rig.bindings.context,
        cost_presentation=rig.bindings.cost_presentation,
        fx_rates=rig.bindings.fx_rates,
    )
    with _refused("CLOCK"):
        codec.validate_native_account(
            saved,
            replace(state, opening_clock=clock),
            changed,  # type: ignore[arg-type]
        )


def test_an_opening_stamp_must_head_the_published_states() -> None:
    rig, (saved, state) = _marked()
    clock = replace(
        state.opening_clock,
        opened_as_of=START - timedelta(seconds=1),
        opening_decision_index=0,
    )
    changed = SimpleNamespace(
        opening_clock=clock,
        opening=rig.bindings.opening,
        context=rig.bindings.context,
        cost_presentation=rig.bindings.cost_presentation,
        fx_rates=rig.bindings.fx_rates,
    )
    with _refused("CLOCK"):
        codec.validate_native_account(
            saved,
            replace(state, opening_clock=clock),
            changed,  # type: ignore[arg-type]
        )


def test_an_opening_at_source_end_cannot_have_a_history() -> None:
    rig, (saved, state) = _marked()
    clock = AccountClock(0, None, START, 0, state.opening_clock.mapping_identity, True)
    changed = SimpleNamespace(
        opening_clock=clock,
        opening=rig.bindings.opening,
        context=rig.bindings.context,
        cost_presentation=rig.bindings.cost_presentation,
        fx_rates=rig.bindings.fx_rates,
    )
    with _refused("CLOCK"):
        codec.validate_native_account(
            saved,
            replace(state, opening_clock=clock),
            changed,  # type: ignore[arg-type]
        )


def test_clock_context_refuses_a_foreign_clock_and_the_wrong_role() -> None:
    rig = Rig()
    context = rig.bindings.context
    clock = rig.bindings.opening_clock
    validate_clock_context(rig.owner, clock, context)
    with _refused("CLOCK"):
        validate_clock_context(rig.owner, cast("Any", SimpleNamespace()), context)
    with _refused("PROVENANCE"):
        validate_clock_context(
            rig.owner, replace(clock, mapping_identity="9" * 64), context
        )
    with _refused("CLOCK"):
        validate_clock_context(
            rig.owner,
            replace(clock, opened_as_of=None, opening_decision_index=0)
            if False
            else AccountClock(0, START, None, 0, IDENTITY, False),
            context,
        )
    with _refused("CLOCK"):
        validate_clock_context(BOOK_ACCOUNT_ID, clock, context)
    book = AccountClock(0, START, None, 0, IDENTITY, False)
    validate_clock_context(BOOK_ACCOUNT_ID, book, context)
    with _refused("CLOCK"):
        validate_clock_context(
            BOOK_ACCOUNT_ID, replace(book, opened_as_of=START), context
        )


def test_owner_origins_keep_book_and_member_roles_apart() -> None:
    rig = Rig()
    learned, departure, book = (
        rig.origin(0),
        rig.origin(0, "departure"),
        rig.origin(0, "book"),
    )
    validate_owner_origin(rig.owner, learned)
    validate_owner_origin(rig.owner, departure)
    validate_owner_origin(BOOK_ACCOUNT_ID, book)
    for owner, origin in (
        (BOOK_ACCOUNT_ID, learned),
        (rig.owner, replace(learned, agent_id="other")),
        (rig.owner, book),
        (BOOK_ACCOUNT_ID, replace(book, book_id="another-book")),
        (BOOK_ACCOUNT_ID, replace(book, member_revisions=((BOOK_ACCOUNT_ID, 1),))),
    ):
        with _refused("PROVENANCE"):
            validate_owner_origin(owner, origin)


def test_the_origin_graph_checks_every_retained_origin_and_a_closing_origin() -> None:
    rig, (_, state) = _marked()
    validate_origin_graph(state)
    with _refused("PROVENANCE"):
        validate_origin_graph(replace(state, owner_id="other"))
    link = state.links[0]
    stray = replace(
        link.origin_target,
        target=replace(link.origin_target.target, instrument="OTHER"),
    )
    with _refused("OWNER"):
        validate_origin_graph(replace(state, links=(), queued_target=stray))
    queued = replace(
        state.links[0].origin_target, origin=state.links[0].origin_target.origin
    )
    withdrawn = st.QueueDisposition(queued, None, 1, START, "withdrawn")
    replaced = st.QueueDisposition(queued, queued, 1, START, "superseded")
    validate_origin_graph(replace(state, queue_dispositions=(withdrawn, replaced)))
    with _refused("PROVENANCE"):
        validate_origin_graph(
            replace(state, owner_id="other", queue_dispositions=(withdrawn,), links=())
        )
    closing = replace(state, lifecycle=st.Closing(rig.origin(2, "departure")))
    validate_origin_graph(closing)
    with _refused("PROVENANCE"):
        validate_origin_graph(
            replace(
                state,
                lifecycle=st.Closing(
                    replace(rig.origin(2, "departure"), agent_id="other")
                ),
            )
        )
    with pytest.raises(AssertionError):
        validate_origin_graph(replace(state, lifecycle=object()))  # type: ignore[arg-type]
    held = replace(state, queued_target=queued)
    validate_origin_graph(held)


def test_the_wire_envelope_refuses_another_version_and_malformed_bytes() -> None:
    _, (saved, _) = _marked()
    assert saved.native_fragment is not None
    wire = json.loads(saved.native_fragment)
    wire["version"] = 1
    with _refused("PROFILE"):
        codec.decode_native_state(json.dumps(wire).encode())
    with _refused("STATE"):
        codec.decode_native_state(b"not json")
    wire["version"] = 2
    wire["native_payload"] = "zz"
    with _refused("STATE"):
        codec.decode_native_state(json.dumps(wire).encode())


def test_encoding_an_unobserved_state_keeps_its_absent_observation() -> None:
    _, (_, state) = _fresh()
    assert codec.decode_native_state(codec.encode_native_state(state)) == state


def test_the_captured_encoder_refuses_a_serializer_it_does_not_trust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, (_, state) = _marked()

    class Foreign:
        def __reduce__(self) -> tuple[type, tuple[object, ...]]:
            return (Foreign, ())

    monkeypatch.setattr(
        codec._Wire, "__pydantic_serializer__", Foreign(), raising=False
    )
    with _refused("STATE"):
        codec._captured_bytes(state)
    assert state.instrument == INSTRUMENT


class _Credit:
    """Accept the one retained payload, as an admitted capture would."""

    def __init__(self) -> None:
        self.kept: list[bytes] = []

    def retain(self, payload: bytes) -> None:
        self.kept.append(payload)


class _Capture:
    """Hand out one credit per encoding, remembering the bound it was asked for."""

    def __init__(self) -> None:
        self.credit = _Credit()
        self.bounds: list[object] = []

    @contextmanager
    def encoding(self, bound: object) -> Generator[_Credit]:
        self.bounds.append(bound)
        yield self.credit


def test_a_captured_encoding_is_the_same_bytes_under_a_declared_bound() -> None:
    rig, (saved, state) = _marked()
    capture = _Capture()
    fragment = codec.encode_native_state(state, capture=capture)  # type: ignore[arg-type]
    assert fragment == saved.native_fragment
    assert capture.credit.kept == [fragment]
    assert len(capture.bounds) == 1


def test_a_captured_snapshot_restores_to_the_uncaptured_one() -> None:
    rig, (saved, _) = _marked()
    capture = _Capture()
    candidate = rig.account.snapshot(capture=capture)  # type: ignore[arg-type]
    assert candidate.native_fragment == saved.native_fragment
    assert capture.credit.kept == [saved.native_fragment]


class _Alien:
    """A value of no declared variant, standing in for corrupted local state."""


def test_exhaustiveness_guards_fire_on_values_of_no_declared_kind() -> None:
    rig, (saved, state) = _marked()
    with pytest.raises(AssertionError):
        validate_owner_origin(rig.owner, cast("Any", _Alien()))
    with pytest.raises(AssertionError):
        _validate(rig, (saved, state), valuation=_Alien())
