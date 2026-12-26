"""Bounded learned-revision access using pure retained state metadata."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from datetime import UTC, datetime, timedelta
from typing import NoReturn

import pytest

from liq.evolution.ecology import account_origin, agent
from liq.evolution.ecology.checkpoint_state import StateRefused
from tests.facts.test_agent_state import _founded, _pending_checkpoint

type MetadataPair = (
    tuple[str, int]
    | tuple[str]
    | tuple[str, int, int]
    | tuple[int, int]
    | list[str | int]
)
type RevisionMetadata = tuple[MetadataPair, ...] | list[tuple[str, int]]


def _live() -> agent.PopulationState:
    return agent.PopulationState.restored(_pending_checkpoint())


def _required() -> None:
    assert hasattr(agent.PopulationState, "learned_revision"), (
        "native provenance needs current learned revisions rather than birth vocabulary versions"
    )
    assert hasattr(agent.PopulationState, "shown_origin"), (
        "native provenance needs bounded current post-normalization origin metadata"
    )


def test_current_learned_revision_is_distinct_from_birth_vocabulary() -> None:
    # Given: pure learned-state metadata with unchanged heritable vocabulary.
    _required()
    live = _founded()
    first = live.agent_ids()[0]
    before = live.learned_revision(first)
    vocabulary = live.versions(first)
    name, value = next(iter(live.learned_state(first).items()))
    # When: an ordinary metadata learn updates that row.
    live.learn(first, {name: value + 1.0})
    # Then: learned revision changes while the birth contract does not.
    assert live.learned_revision(first) == before + 1
    assert live.versions(first) == vocabulary


def test_shown_origin_preserves_actual_retained_reading_metadata() -> None:
    # Given: an existing validated pure checkpoint, not a market stream.
    _required()
    saved = _pending_checkpoint()
    live = agent.PopulationState.restored(saved)
    before = live.snapshot()
    assert saved.pending is not None and saved.state_versions is not None
    # When: its bounded current origin is read.
    origin = live.shown_origin()
    # Then: origin, maturity and canonical actual revisions come from that same reading.
    assert origin.as_of == saved.pending.as_of
    assert origin.decision_index == saved.pending.origin_index
    assert origin.matures_at_index == saved.pending.matures_at_index
    assert origin.member_revisions == tuple(sorted(saved.state_versions.items()))
    assert live.snapshot() == before
    with pytest.raises(FrozenInstanceError):
        setattr(origin, fields(origin)[0].name, origin.decision_index + 1)


def test_origin_access_does_not_snapshot_or_copy_pending_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the actual metadata owner, after legitimate restoration is complete.
    _required()
    live = _live()
    first = live.agent_ids()[0]

    def forbidden(self: agent.PopulationState) -> NoReturn:
        raise AssertionError(
            "bounded origin access copied complete snapshot/pending arrays"
        )

    monkeypatch.setattr(agent.PopulationState, "snapshot", forbidden)
    monkeypatch.setattr(agent.PopulationState, "_pending", forbidden)
    # When: current revision/origin are read through their real methods.
    revision, origin = live.learned_revision(first), live.shown_origin()
    # Then: the scalar/canonical metadata is returned without invoking either full copy.
    assert dict(origin.member_revisions)[first] == revision


def test_shown_origin_refuses_edited_learned_state_while_reading_is_pending() -> None:
    # Given: pending pure metadata, then an explicitly changed learned row.
    _required()
    live = _live()
    first = live.agent_ids()[0]
    name, value = next(iter(live.learned_state(first).items()))
    live.learn(first, {name: value + 1.0})
    revision = live.learned_revision(first)
    # When: stale provenance is requested before an outcome can be consumed.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        live.shown_origin()
    # Then: refusal did not mutate the current learned revision.
    assert live.learned_revision(first) == revision


def test_shown_origin_is_unavailable_before_and_after_a_metadata_reading() -> None:
    # Given: a fresh metadata owner and an existing pure pending state.
    _required()
    with pytest.raises(StateRefused, match="PROVENANCE"):
        _founded().shown_origin()
    live = _live()
    original = live.shown_origin()
    # When: the existing arithmetic metadata reading is consumed, without market data.
    live.observe(
        original.as_of + timedelta(seconds=1), dict.fromkeys(live.agent_ids(), 0.0)
    )
    # Then: that old origin cannot be exposed as another live reading.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        live.shown_origin()


def test_revision_capture_precedes_metadata_departure_and_dead_lookup_refuses() -> None:
    # Given: an actual metadata member, before its row is removed.
    _required()
    live = _founded()
    first = live.agent_ids()[0]
    revision = live.learned_revision(first)
    # When: the metadata-only retirement removes that living row.
    live.retire(first, died_at=datetime(2026, 1, 1, tzinfo=UTC))
    # Then: the saved revision remains plain metadata; dead/foreign lookup has no fallback.
    assert type(revision) is int
    with pytest.raises(KeyError):
        live.learned_revision(first)
    with pytest.raises(KeyError):
        live.learned_revision("foreign-owner")


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        (("owner", 1), ["other", 2]),
        (("owner",),),
        (("owner", 1, 2),),
        ((1, 1),),
        (("", 1),),
        (("owner", True),),
        (("owner", -1),),
        (("owner", 1), ("owner", 2)),
        (("z", 1), ("a", 2)),
        (),
    ],
)
def test_shown_origin_refuses_mutable_or_noncanonical_revision_metadata(
    pairs: RevisionMetadata,
) -> None:
    # Given: pure origin metadata, with no price, signal or execution record.
    _required()
    constructor = account_origin.ShownOrigin
    control = constructor(0, datetime(2026, 1, 1, tzinfo=UTC), 1, (("owner", 1),))
    # When: tuple/pair/identity/revision structure contradicts the portable contract.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        replace(control, member_revisions=pairs)
    # Then: the legitimate immutable canonical control is unchanged.
    assert control.member_revisions == (("owner", 1),)
