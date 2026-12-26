"""Owned opaque markers instrument actual restoration bodies without financial state."""

from types import SimpleNamespace

import pytest


def setup(monkeypatch):
    from liq.evolution.ecology.adapters import native_account as owner
    from liq.evolution.ecology.adapters import native_account_factory as factory

    configuration_json = getattr(factory, "_configuration_json", None)
    monkeypatch.setattr(
        factory,
        "_configuration_json",
        lambda value: value.model_dump_json(),
        raising=False,
    )
    events, failures, cursor, copies = [], {}, object(), []

    def effect(name, *values):
        events.append((name, *values))
        if name in failures:
            raise failures[name]

    def detach(value):
        effect("detach", value)
        result = object()
        copies.append((value, result))
        return result

    class Step:
        def snapshot(self):
            effect("cursor")
            return cursor

    opening = SimpleNamespace(agent=object(), sizer=object(), step=Step(), log=object())
    bindings = SimpleNamespace(
        opening=opening, cost_presentation=object(), context=object()
    )
    saved = SimpleNamespace(
        native_fragment=b"opaque-neutral-payload",
        cursor=cursor,
        states=(object(),),
        fills=(object(),),
        rejections=(object(),),
        events=(object(),),
        equity=object(),
        held=object(),
        charged=object(),
        pending=object(),
    )

    class Projection:
        def __init__(self, name):
            self.name = name
            self.value = name

        def model_dump_json(self):
            effect(self.name, state)
            return self.value

    checkpoint = SimpleNamespace(
        provider_config=Projection("provider"), simulator_config=Projection("config")
    )
    continuation = SimpleNamespace(native_checkpoint=checkpoint)
    link = SimpleNamespace(native_parent_id="held-link")
    state = SimpleNamespace(
        native=continuation,
        queued_target=object(),
        links=(SimpleNamespace(native_parent_id="other-link"), link),
        live_parent_id="held-link",
        valuation=object(),
        lifecycle=object(),
        admission_state=object(),
        queue_dispositions=(object(),),
        next_native_fill_offset=object(),
        next_native_rejection_offset=object(),
        next_native_retired_offset=object(),
    )
    session, clock = object(), object()

    class Candidate(owner.NativeEcologyAccount):
        def __init__(self, supplied, restored_session):
            effect("construct", supplied, restored_session)
            self.bindings, self._session = supplied, restored_session

    def decode(payload):
        assert payload is saved.native_fragment
        effect("decode", payload)
        return state

    def validate(snapshot, decoded, supplied):
        assert snapshot is saved and decoded is state and supplied is bindings
        effect("validate", decoded)

    def restore_session(decoded, *, expected_context):
        assert decoded is continuation and expected_context is bindings.context
        effect("session", decoded, expected_context)
        return session

    def preflight(_self, supplied_opening, supplied_clock):
        assert supplied_opening is opening and supplied_clock is clock
        effect("preflight")
        return bindings

    monkeypatch.setattr(owner, "decode_native_state", decode)
    monkeypatch.setattr(factory, "decode_native_state", decode)
    monkeypatch.setattr(owner, "validate_native_account", validate)
    monkeypatch.setattr(owner, "_detached_state", detach, raising=False)
    monkeypatch.setattr(
        owner.SimulatorSession, "restore", staticmethod(restore_session)
    )
    monkeypatch.setattr(factory, "NativeEcologyAccount", Candidate)
    monkeypatch.setattr(factory.NativeAccountFactory, "_preflight", preflight)
    selected = object.__new__(factory.NativeAccountFactory)
    for name, value in (
        ("presentation", bindings.cost_presentation),
        ("work", None),
        ("_provider_json", "provider"),
        ("_simulator_json", "config"),
    ):
        object.__setattr__(selected, name, value)

    def invoke(route, **changes):
        if route == "factory":
            return selected.restore(saved, opening=opening, clock=clock)
        if route == "decoded":
            return selected._restore_decoded(
                saved, state, opening=opening, bindings=bindings
            )
        values = {
            "agent": opening.agent,
            "sizer": opening.sizer,
            "simulator": bindings.cost_presentation,
            "step": opening.step,
            "log": opening.log,
            "native_bindings": bindings,
        }
        values.update(changes)
        restored = vars(owner.NativeEcologyAccount)["restored"].__get__(None, Candidate)
        return restored(saved, **values)

    return SimpleNamespace(
        owner=owner,
        factory=factory,
        configuration_json=configuration_json,
        selected=selected,
        saved=saved,
        state=state,
        bindings=bindings,
        opening=opening,
        checkpoint=checkpoint,
        continuation=continuation,
        session=session,
        events=events,
        copies=copies,
        failures=failures,
        invoke=invoke,
        Candidate=Candidate,
        cursor=cursor,
    )


def require_candidate(held, candidate):
    assert type(candidate) is held.Candidate
    assert candidate.bindings is held.bindings and candidate._session is held.session
    assert candidate.states is not held.saved.states
    assert len(candidate.states) == len(held.saved.states) == len(held.copies)
    for original, (source, output), actual in zip(
        held.saved.states, held.copies, candidate.states, strict=True
    ):
        assert source is original and actual is output and actual is not original
    for name in ("fills", "rejections", "events"):
        assert getattr(candidate, name) == list(getattr(held.saved, name))
        assert getattr(candidate, name) is not getattr(held.saved, name)
        assert all(
            actual is original
            for actual, original in zip(
                getattr(candidate, name), getattr(held.saved, name), strict=True
            )
        )
    for name in ("equity", "held", "charged", "pending"):
        assert getattr(candidate, name) is getattr(held.saved, name)
    assert candidate._queued is held.state.queued_target
    assert candidate._links == list(held.state.links)
    assert candidate._links is not held.state.links
    assert candidate._live_parent is held.state.links[1]
    for name, original in (
        ("_valuation", "valuation"),
        ("_lifecycle", "lifecycle"),
        ("_admission", "admission_state"),
        ("_fill_offset", "next_native_fill_offset"),
        ("_rejection_offset", "next_native_rejection_offset"),
        ("_retired_offset", "next_native_retired_offset"),
    ):
        assert getattr(candidate, name) is getattr(held.state, original)
    assert candidate._queue_dispositions == list(held.state.queue_dispositions)
    assert candidate._queue_dispositions is not held.state.queue_dispositions


@pytest.fixture
def held(monkeypatch):
    return setup(monkeypatch)
