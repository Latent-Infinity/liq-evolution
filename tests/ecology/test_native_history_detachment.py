"""Technical mapping isolation through the actual held native owner route."""

from dataclasses import dataclass
from types import MappingProxyType

import pytest

from . import native_restore_once_cases as cases

held = cases.held


@dataclass(frozen=True, slots=True)
class TechnicalState[T]:
    exposures: dict[str, T]
    marker: T


def technical_state():
    key, value, marker = "".join(("owned", "-key")), object(), object()
    return TechnicalState({key: value}, marker)


def real_detacher(held, monkeypatch):
    from liq.evolution.ecology.account_state import _detached_state

    copies = []

    def detach(value):
        held.events.append(("detach", value))
        result = _detached_state(value)
        copies.append((value, result))
        return result

    monkeypatch.setattr(held.owner, "_detached_state", detach, raising=False)
    return copies


@pytest.mark.parametrize("route", ["factory", "direct", "decoded"])
@pytest.mark.parametrize("history", ["distinct", "repeated", "empty"])
def test_connected_history_is_read_only_and_independent(
    held, monkeypatch, route, history
):
    left, right = technical_state(), technical_state()
    held.saved.states = {
        "distinct": (left, right),
        "repeated": (left, left),
        "empty": (),
    }[history]
    copies = real_detacher(held, monkeypatch)

    candidate = held.invoke(route)

    assert len(copies) == len(held.saved.states)
    assert len(candidate.states) == len(copies)
    assert candidate.states is not held.saved.states
    for original, (source, detached), actual in zip(
        held.saved.states, copies, candidate.states, strict=True
    ):
        assert source is original and actual is detached and actual is not original
        assert type(actual.exposures) is MappingProxyType
        assert actual.marker is original.marker
        original_key = next(iter(original.exposures))
        assert next(iter(actual.exposures)) is original_key
        assert actual.exposures[original_key] is original.exposures[original_key]
        with pytest.raises(TypeError):
            actual.exposures[original_key] = object()
    if history == "repeated":
        assert candidate.states[0] is not candidate.states[1]
        assert candidate.states[0].exposures is not candidate.states[1].exposures
    for original in (left, right):
        original.exposures.clear()
    assert all(len(value.exposures) == 1 for value in candidate.states)
    names = [event[0] for event in held.events]
    assert names[names.index("construct") + 1 :] == ["detach"] * len(copies)
    assert names.count("decode") == (0 if route == "decoded" else 1)
    for name in ("fills", "rejections", "events"):
        assert getattr(candidate, name) is not getattr(held.saved, name)
        assert all(
            actual is original
            for actual, original in zip(
                getattr(candidate, name), getattr(held.saved, name), strict=True
            )
        )


def test_existing_detacher_preserves_technical_marker_and_mapping_values(
    held, monkeypatch
):
    original = technical_state()
    copies = real_detacher(held, monkeypatch)

    detached = held.owner._detached_state(original)

    assert copies == [(original, detached)]
    assert detached is not original and detached.exposures is not original.exposures
    assert dict(detached.exposures) == original.exposures
    assert detached.marker is original.marker
    key = next(iter(original.exposures))
    assert next(iter(detached.exposures)) is key
    assert detached.exposures[key] is original.exposures[key]
    with pytest.raises(TypeError):
        detached.exposures[key] = object()
    retained = detached.exposures[key]
    original.exposures[key] = object()
    assert detached.exposures[key] is retained


@pytest.mark.parametrize("route", ["factory", "direct", "decoded"])
@pytest.mark.parametrize("stage", ["detach", "fills"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_partial_copy_preserves_primary_and_joint_assignment(
    held, monkeypatch, route, stage, error_type
):
    held.saved.states = tuple(technical_state() for _ in range(3))
    copies = real_detacher(held, monkeypatch)
    original_detach = held.owner._detached_state
    created, attempted = [], []
    construct = held.Candidate.__init__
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

    def capture(candidate, bindings, session):
        construct(candidate, bindings, session)
        created.append(candidate)

    def detach(value):
        attempted.append(value)
        if stage == "detach" and len(attempted) == 2:
            held.events.append(("detach-failure", value))
            raise primary
        return original_detach(value)

    class RefusedFills:
        def __iter__(self):
            yield object()
            held.events.append(("fills-failure",))
            raise primary

    monkeypatch.setattr(held.Candidate, "__init__", capture)
    monkeypatch.setattr(held.owner, "_detached_state", detach)
    if stage == "fills":
        held.saved.fills = RefusedFills()

    with pytest.raises(error_type) as caught:
        held.invoke(route)

    assert caught.value is primary and primary.__cause__ is cause
    assert primary.__context__ is context
    trace = primary.__traceback__
    while trace is not None and trace is not tail:
        trace = trace.tb_next
    assert trace is tail
    assert len(created) == 1
    assert (
        not {"states", "fills", "rejections", "events", "equity"}
        & vars(created[0]).keys()
    )
    expected_attempts, expected_copies = (2, 1) if stage == "detach" else (3, 3)
    assert len(attempted) == expected_attempts and len(copies) == expected_copies
    assert all(
        actual is original
        for actual, original in zip(
            attempted, held.saved.states[:expected_attempts], strict=True
        )
    )
    assert held.events[-1][0] == stage + "-failure"
