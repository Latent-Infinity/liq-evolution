"""Structural checks for the completed-decision callback boundary."""

from collections.abc import Iterator
from typing import Self

import pytest

from liq.evolution.ecology.adapters import NullBarSource
from liq.evolution.ecology.config import EcologyConfig
from liq.evolution.ecology.driver import WalkCursor, walk
from liq.evolution.ecology.logctx import RunLog
from liq.evolution.ecology.types import BarWindow


class _Recorder:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def bind(self, **_values: str) -> Self:
        return self

    def info(self, event: str, /) -> None:
        self.events.append(event)


class _ObservedSource:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def windows(self) -> Iterator[BarWindow]:
        for window in NullBarSource(window_count=2).windows():
            self.events.append("pull")
            yield window


def test_completed_decision_follows_visit_cursor_and_log_before_next_pull() -> None:
    events: list[str] = []
    config = EcologyConfig(run_id="checkpoint-boundary")
    cursor = WalkCursor.start(config)

    def visit(_window: BarWindow) -> None:
        events.append("visit")

    def on_decision(window: BarWindow, current: WalkCursor) -> None:
        assert current is cursor
        assert current.report().visits[-1].as_of == window.as_of
        assert events[-1] == "decision_point_shown"
        events.append("callback")

    report = walk(
        _ObservedSource(events),
        config,
        visit=visit,
        cursor=cursor,
        log=RunLog(run_id=config.run_id, writer=_Recorder(events)),
        on_decision=on_decision,
    )

    assert events == ["pull", "visit", "decision_point_shown", "callback"] * 2
    assert report == cursor.report()


def test_callback_failure_does_not_pull_another_window() -> None:
    events: list[str] = []
    config = EcologyConfig(run_id="checkpoint-boundary")
    cursor = WalkCursor.start(config)

    def refuse(_window: BarWindow, _cursor: WalkCursor) -> None:
        raise RuntimeError("checkpoint failed")

    with pytest.raises(RuntimeError, match="checkpoint failed"):
        walk(_ObservedSource(events), config, cursor=cursor, on_decision=refuse)

    assert events == ["pull"]
    assert len(cursor.report().visits) == 1


def test_account_snapshot_uses_current_walk_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    events: list[str] = []
    config = EcologyConfig(run_id="account-boundary")
    cursor = WalkCursor.start(config)
    saved = []
    monkeypatch.setattr(accounts, "visit", lambda *_args, **_kwargs: None)

    def capture(_window: BarWindow, current: WalkCursor) -> None:
        snapshot = accounts.snapshot()
        assert snapshot.history == current.report()
        saved.append(snapshot)

    result = accounts.run(
        _ObservedSource(events), config, cursor=cursor, on_decision=capture
    )

    assert len(saved) == 2
    assert len(saved[0].history.visits) == 1
    assert saved[-1].history == result.history == cursor.report()


def test_steady_state_forwards_completed_decision_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.ecology.test_steady_state import _loop, _turnover

    loop = _loop(turnover=_turnover())
    events: list[str] = []

    def capture(_window: BarWindow, _cursor: WalkCursor) -> None:
        events.append("callback")

    def stop(*_args, **kwargs):
        assert kwargs["on_decision"] is capture
        raise RuntimeError("stopped")

    monkeypatch.setattr(loop.accounts, "run", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        loop.run(_ObservedSource(events), on_decision=capture)


def test_reentrant_account_walk_is_refused_before_another_source_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    events: list[str] = []
    config = EcologyConfig(run_id="account-boundary")
    monkeypatch.setattr(accounts, "visit", lambda *_args, **_kwargs: None)

    def reenter(_window: BarWindow, _cursor: WalkCursor) -> None:
        accounts.run(_ObservedSource(events), config)

    with pytest.raises(StateRefused) as refusal:
        accounts.run(_ObservedSource(events), config, on_decision=reenter)
    assert refusal.value.reason == "STATE"
    assert events == ["pull"]
    assert accounts._active_cursor is None


def test_account_snapshot_refuses_incomplete_visit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    config = EcologyConfig(run_id="account-boundary")

    def visiting(*_args, **_kwargs):
        with pytest.raises(StateRefused, match="STATE"):
            accounts.snapshot()

    monkeypatch.setattr(accounts, "visit", visiting)
    result = accounts.run(_ObservedSource([]), config)
    assert len(result.history.visits) == 2


@pytest.mark.parametrize("failure_point", ["visit", "callback"])
def test_failed_account_walk_cannot_be_snapshotted_or_reused(
    monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    config = EcologyConfig(run_id="account-boundary")
    events: list[str] = []

    def visit(*_args, **_kwargs):
        if failure_point == "visit":
            raise RuntimeError("failure")

    def callback(_window: BarWindow, _cursor: WalkCursor) -> None:
        if failure_point == "callback":
            raise RuntimeError("failure")

    monkeypatch.setattr(accounts, "visit", visit)
    with pytest.raises(RuntimeError, match="failure"):
        accounts.run(_ObservedSource(events), config, on_decision=callback)
    with pytest.raises(StateRefused, match="STATE"):
        accounts.snapshot()
    with pytest.raises(StateRefused, match="STATE"):
        accounts.run(_ObservedSource(events), config)
    assert events == ["pull"]


def test_interrupted_account_walk_remains_poisoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    monkeypatch.setattr(accounts, "visit", lambda *_args, **_kwargs: None)

    def interrupt(_window: BarWindow, _cursor: WalkCursor) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        accounts.run(
            _ObservedSource([]),
            EcologyConfig(run_id="interrupt"),
            on_decision=interrupt,
        )
    with pytest.raises(StateRefused, match="STATE"):
        accounts.snapshot()


def test_log_failure_poisoned_account_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    class BrokenRecorder(_Recorder):
        def info(self, event: str, /) -> None:
            raise RuntimeError("log failed")

    accounts = _accounts()
    accounts.log = RunLog(run_id="broken-log", writer=BrokenRecorder([]))
    monkeypatch.setattr(accounts, "visit", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match="log failed"):
        accounts.run(_ObservedSource([]), EcologyConfig(run_id="broken-log"))
    with pytest.raises(StateRefused, match="STATE"):
        accounts.snapshot()


def test_source_failure_poisoned_account_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    class BrokenSource:
        def windows(self) -> Iterator[BarWindow]:
            yield next(NullBarSource(window_count=1).windows())
            raise RuntimeError("source failed")

    accounts = _accounts()
    monkeypatch.setattr(accounts, "visit", lambda *_args, **_kwargs: None)
    with pytest.raises(RuntimeError, match="source failed"):
        accounts.run(BrokenSource(), EcologyConfig(run_id="broken-source"))
    with pytest.raises(StateRefused, match="STATE"):
        accounts.snapshot()


@pytest.mark.parametrize("operation", ["visit", "open", "close"])
def test_failed_account_walk_refuses_further_mutations(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    config = EcologyConfig(run_id="failed-mutation")
    window = next(NullBarSource(window_count=1).windows())

    def fail(*_args, **_kwargs):
        raise RuntimeError("failure")

    with monkeypatch.context() as temporary:
        temporary.setattr(accounts, "visit", fail)
        with pytest.raises(RuntimeError, match="failure"):
            accounts.run(_ObservedSource([]), config)
    with pytest.raises(StateRefused, match="STATE"):
        if operation == "visit":
            accounts.visit(window)
        elif operation == "open":
            accounts.open("unused", as_of=window.as_of)
        else:
            accounts.close("unused", as_of=window.as_of)


def test_decision_boundary_requires_live_completed_owner_and_exact_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    config = EcologyConfig(run_id="boundary-admission")
    cursor = WalkCursor.start(config)
    events: list[str] = []
    with pytest.raises(StateRefused, match="STATE"):
        accounts.require_decision_boundary(cursor)

    def visit(*_args, **_kwargs):
        with pytest.raises(StateRefused, match="STATE"):
            accounts.require_decision_boundary(cursor)
        events.append("visit")

    def callback(_window: BarWindow, current: WalkCursor) -> None:
        clone = WalkCursor.restored(current.snapshot(), config=config)
        assert clone == current and clone is not current
        with pytest.raises(StateRefused, match="CLOCK"):
            accounts.require_decision_boundary(clone)
        accounts.require_decision_boundary(current)
        events.append("admitted")

    monkeypatch.setattr(accounts, "visit", visit)
    accounts.run(_ObservedSource([]), config, cursor=cursor, on_decision=callback)
    assert events == ["visit", "admitted"] * 2
    with pytest.raises(StateRefused, match="STATE"):
        accounts.require_decision_boundary(cursor)
    accounts._walk_failed = True
    with pytest.raises(StateRefused, match="STATE"):
        accounts.require_decision_boundary(cursor)


def test_capture_source_requires_the_active_source_and_cursor(monkeypatch) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    class EqualSource(_ObservedSource):
        def __eq__(self, other: Self) -> bool:
            return type(self) is type(other)

    accounts = _accounts()
    config = EcologyConfig(run_id="capture-source")
    cursor = WalkCursor.start(config)
    source, other = EqualSource([]), EqualSource([])
    assert source == other and source is not other
    with pytest.raises(StateRefused, match="STATE"):
        accounts.require_capture_source(source, cursor)

    def visit(*_args, **_kwargs):
        with pytest.raises(StateRefused, match="STATE"):
            accounts.require_capture_source(source, cursor)

    def callback(_window, current):
        assert source == other and source is not other
        accounts.require_capture_source(source, current)
        with pytest.raises(StateRefused, match="PROVENANCE"):
            accounts.require_capture_source(other, current)
        clone = WalkCursor.restored(current.snapshot(), config=config)
        with pytest.raises(StateRefused, match="CLOCK"):
            accounts.require_capture_source(source, clone)

    monkeypatch.setattr(accounts, "visit", visit)
    accounts.run(source, config, cursor=cursor, on_decision=callback)
    assert other.events == []
    assert accounts._active_source is None
    with pytest.raises(StateRefused, match="STATE"):
        accounts.require_capture_source(source, cursor)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_capture_releases_active_source_and_preserves_poison(
    monkeypatch, failure
) -> None:
    from liq.evolution.ecology.checkpoint_state import StateRefused
    from tests.ecology.test_checkpoint_state import _accounts

    accounts = _accounts()
    source = _ObservedSource([])
    config = EcologyConfig(run_id="capture-source-failed")
    cursor = WalkCursor.start(config)
    monkeypatch.setattr(accounts, "visit", lambda *_args, **_kwargs: None)

    def callback(_window, current):
        accounts.require_capture_source(source, current)
        raise failure

    with pytest.raises(failure):
        accounts.run(source, config, cursor=cursor, on_decision=callback)
    assert accounts._active_source is None and accounts._active_cursor is None
    with pytest.raises(StateRefused, match="STATE"):
        accounts.require_capture_source(source, cursor)
