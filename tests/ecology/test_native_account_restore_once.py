"""Actual owner/factory control flow with all monetary/native bodies intercepted."""

import pytest

from . import native_restore_once_cases as cases

held = cases.held


@pytest.mark.parametrize("route", ["factory", "direct", "decoded"])
def test_one_decoded_identity_reaches_provenance_validation_session_and_candidate(
    held, route
):
    candidate = held.invoke(route)
    expected = (
        [
            "preflight",
            "decode",
            "provider",
            "config",
            "cursor",
            "validate",
            "session",
            "construct",
            "detach",
        ]
        if route == "factory"
        else (
            ["cursor", "decode", "validate", "session", "construct", "detach"]
            if route == "direct"
            else [
                "provider",
                "config",
                "cursor",
                "validate",
                "session",
                "construct",
                "detach",
            ]
        )
    )
    assert [event[0] for event in held.events] == expected
    cases.require_candidate(held, candidate)


@pytest.mark.parametrize(
    "port", ["agent", "sizer", "simulator", "step", "log", "native_bindings"]
)
def test_direct_foreign_ports_refuse_before_decode(held, port):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    changes = {port: None if port == "native_bindings" else object()}
    with pytest.raises(StateRefused, match="PROVENANCE"):
        held.invoke("direct", **changes)
    assert not held.events


@pytest.mark.parametrize("route", ["factory", "direct"])
def test_missing_fragment_keeps_established_admission_order(held, route):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    held.saved.native_fragment = None
    with pytest.raises(
        StateRefused, match="PROFILE" if route == "factory" else "PROVENANCE"
    ):
        held.invoke(route)
    assert [event[0] for event in held.events] == (
        ["preflight"] if route == "factory" else []
    )


@pytest.mark.parametrize("route", ["factory", "direct", "decoded"])
def test_foreign_cursor_never_validates_or_constructs(held, route):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    held.saved.cursor = object()
    with pytest.raises(StateRefused, match="PROVENANCE"):
        held.invoke(route)
    names = [event[0] for event in held.events]
    assert names == (
        ["preflight", "decode", "provider", "config", "cursor"]
        if route == "factory"
        else (["cursor"] if route == "direct" else ["provider", "config", "cursor"])
    )


@pytest.mark.parametrize("projection", ["provider_config", "simulator_config"])
@pytest.mark.parametrize("route", ["factory", "decoded"])
def test_factory_provenance_mismatch_precedes_owner_and_session(
    held, projection, route
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    getattr(held.checkpoint, projection).value = "foreign"
    with pytest.raises(StateRefused, match="PROVENANCE"):
        held.invoke(route)
    assert [event[0] for event in held.events] == (
        ["preflight", "decode", "provider", "config"]
        if route == "factory"
        else ["provider", "config"]
    )


@pytest.mark.parametrize(
    "route,stage",
    [
        ("factory", stage)
        for stage in (
            "preflight",
            "decode",
            "provider",
            "config",
            "cursor",
            "validate",
            "session",
            "construct",
            "detach",
        )
    ]
    + [
        ("direct", stage)
        for stage in ("cursor", "decode", "validate", "session", "construct", "detach")
    ]
    + [
        ("decoded", stage)
        for stage in (
            "provider",
            "config",
            "cursor",
            "validate",
            "session",
            "construct",
            "detach",
        )
    ],
)
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_actual_errors_and_cancellation_propagate_without_later_effects(
    held, route, stage, error_type
):
    cause, context, primary = (
        LookupError("owned cause"),
        ArithmeticError("owned context"),
        error_type("owned stop"),
    )
    try:
        raise context
    except ArithmeticError:
        try:
            raise primary from cause
        except error_type:
            tail = primary.__traceback__
    held.failures[stage] = primary
    with pytest.raises(error_type) as caught:
        held.invoke(route)
    assert caught.value is primary and primary.__cause__ is cause
    assert primary.__context__ is context
    trace = primary.__traceback__
    while trace is not None and trace is not tail:
        trace = trace.tb_next
    assert trace is tail
    names = [event[0] for event in held.events]
    assert names[-1] == stage
    assert names.count("decode") <= (0 if route == "decoded" else 1)


def test_omitted_step_uses_original_binding_and_no_live_parent_remains_absent(held):
    held.state.links, held.state.live_parent_id = (), None
    candidate = held.invoke("direct", step=None)
    assert candidate._live_parent is None and candidate._links == []
    assert candidate.bindings is held.bindings


@pytest.mark.parametrize("port", ["agent", "sizer", "simulator", "step", "log"])
@pytest.mark.parametrize("route", ["factory", "decoded"])
def test_factory_checks_actual_ports_after_provenance_and_before_candidate(
    held, port, route
):
    from types import SimpleNamespace

    from liq.evolution.ecology.checkpoint_state import StateRefused

    held.bindings.opening = SimpleNamespace(**vars(held.opening))
    if port == "simulator":
        held.bindings.cost_presentation = object()
    else:
        setattr(held.bindings.opening, port, object())
    with pytest.raises(StateRefused, match="PROVENANCE"):
        held.invoke(route)
    assert [event[0] for event in held.events] == (
        ["preflight", "decode", "provider", "config"]
        if route == "factory"
        else ["provider", "config"]
    )


def test_preflight_failure_precedes_missing_fragment_on_factory_route(held):
    primary = LookupError("preflight stop")
    held.saved.native_fragment = None
    held.failures["preflight"] = primary
    with pytest.raises(LookupError) as caught:
        held.invoke("factory")
    assert caught.value is primary and held.events == [("preflight",)]


def test_unmatched_live_parent_uses_none_without_replacing_other_links(held):
    held.state.live_parent_id = "absent-link"
    candidate = held.invoke("direct")
    assert candidate._live_parent is None
    assert candidate._links == list(held.state.links)


def test_public_factory_routes_its_one_decoded_state_and_authorities_to_suffix(
    held, monkeypatch
):
    marker = object()

    def suffix(self, saved, state, *, opening, bindings):
        assert self is held.selected and saved is held.saved and state is held.state
        assert opening is held.opening and bindings is held.bindings
        held.events.append(("suffix",))
        return marker

    monkeypatch.setattr(
        held.factory.NativeAccountFactory, "_restore_decoded", suffix, raising=False
    )
    assert held.invoke("factory") is marker
    assert [event[0] for event in held.events] == ["preflight", "decode", "suffix"]
