"""Portable empty state and source-effect boundaries, without financial records."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import FrozenInstanceError, replace
from datetime import UTC

import pytest

from liq.evolution.ecology import substrate as s
from liq.evolution.ecology.features import FeatureDeclaration, FeatureSet
from liq.evolution.ecology.types import Bar


class Sink:
    """Retain the exact accepted byte stream for this local test."""

    def __init__(self) -> None:
        self.rows: list[bytes] = []

    def append(self, encoded_record: bytes) -> None:
        self.rows.append(encoded_record)

    def prefix(self) -> s.DigestPrefix:
        return s.DigestPrefix(
            len(self.rows),
            sum(map(len, self.rows)),
            hashlib.sha256(b"".join(self.rows)).hexdigest(),
        )


class Tail:
    """Distinguish construction, actual factory entry, iter and next."""

    def __init__(self) -> None:
        self.factory_calls = 0
        self.iter_calls = 0
        self.next_calls = 0

    def __iter__(self) -> Iterator[s.BarRecord]:
        self.factory_calls += 1
        self.iter_calls += 1
        self.next_calls += 1
        return iter(())


def feature(bars: tuple[Bar, ...]) -> float:
    """A declaration only: empty-state tests must never compute it."""
    raise AssertionError("empty source computed a feature")


def features() -> FeatureSet:
    return FeatureSet((FeatureDeclaration("declared", 20, 1, feature),), 200)


def binding() -> s.SubstrateBinding:
    return s.SubstrateBinding(
        "1" * 64,
        "2" * 64,
        "3" * 64,
        "declared-vocabulary",
        200,
        (s.FeatureSpec("declared", 20, 1, "existing-key"),),
        None,
        True,
    )


def opened(tail: Tail, sink: Sink) -> s.SubstrateWalk:
    return s.FeatureSubstrate(tail, features(), "declared-vocabulary").start(
        binding=binding(), sink=sink
    )


def restored(
    saved: s.SubstrateSnapshot, tail: Tail, sink: Sink, chunks: tuple[bytes, ...] = ()
) -> s.SubstrateWalk:
    return s.FeatureSubstrate.restored(
        saved,
        records_tail=tail,
        source_offset=saved.raw_read_index,
        features=features(),
        expected_binding=binding(),
        validated_prefix=saved.digest,
        canonical_chunks=chunks,
        sink=sink,
    )


def test_empty_continuation_is_lazy_and_exhaustion_is_persistent() -> None:
    # Given: a declared empty source and its zero durable prefix.
    tail, sink = Tail(), Sink()
    walk = opened(tail, sink)
    saved = walk.snapshot(committed_prefix=sink.prefix())
    assert tail.factory_calls == 0
    assert saved.raw_read_index == saved.next_decision_index == 0
    assert saved.last_hashed_as_of is saved.last_yielded_as_of is None
    assert not saved.source_eof
    # When: peek observes actual raw exhaustion.
    assert walk.peek_next() is None
    # Then: repeated peek/windows cannot reopen or reread the tail.
    assert walk.peek_next() is None
    assert list(walk.windows()) == []
    assert tail.factory_calls == tail.iter_calls == tail.next_calls == 1
    saved = walk.snapshot(committed_prefix=sink.prefix())
    rebound_tail = Tail()
    rebound = restored(saved, rebound_tail, Sink())
    assert rebound.snapshot(committed_prefix=saved.digest) == saved
    assert rebound.peek_next() is None
    assert rebound_tail.factory_calls == 0
    with pytest.raises(FrozenInstanceError):
        saved.raw_read_index = 1


@pytest.mark.parametrize(
    "damage", ["version", "bool", "offset", "decision", "hash", "time", "eof"]
)
def test_malformed_empty_graph_refuses_before_tail(damage: str) -> None:
    # Given: a valid empty cut with one malformed scalar relation.
    saved = opened(Tail(), Sink()).snapshot(committed_prefix=Sink().prefix())
    changes = {
        "version": {"schema_version": 2},
        "bool": {"raw_read_index": True},
        "offset": {"raw_read_index": 1},
        "decision": {"next_decision_index": 1},
        "hash": {"digest": replace(saved.digest, sha256="not-a-sha")},
        "time": {"last_hashed_as_of": "not-a-time"},
        "eof": {"source_eof": 1},
    }
    malformed = replace(saved, **changes[damage])
    tail = Tail()
    # When/Then: external state refusal precedes every source effect.
    with pytest.raises(s.SubstrateStateError):
        restored(malformed, tail, Sink())
    assert tail.factory_calls == tail.iter_calls == tail.next_calls == 0


def test_binding_and_validated_record_count_refuse_before_chunks_or_source() -> None:
    # Given: a valid cut, an unequal projected durable prefix and observable chunks.
    sink, tail = Sink(), Tail()
    saved = opened(Tail(), sink).snapshot(committed_prefix=sink.prefix())

    def forbidden() -> Iterator[bytes]:
        raise AssertionError("prefix metadata mismatch touched chunks")
        yield b"unreachable"

    # When/Then: scalar equality, not just opaque hash equality, gates reconstruction.
    with pytest.raises(s.SubstrateStateError):
        s.FeatureSubstrate.restored(
            saved,
            records_tail=tail,
            source_offset=0,
            features=features(),
            expected_binding=binding(),
            validated_prefix=replace(saved.digest, records=1),
            canonical_chunks=forbidden(),
            sink=sink,
        )
    assert tail.factory_calls == 0
    with pytest.raises(s.SubstrateStateError):
        s.FeatureSubstrate.restored(
            saved,
            records_tail=tail,
            source_offset=0,
            features=features(),
            expected_binding=replace(binding(), source_identity="4" * 64),
            validated_prefix=saved.digest,
            canonical_chunks=forbidden(),
            sink=sink,
        )
    assert tail.factory_calls == 0


@pytest.mark.parametrize("chunks", [(b"",), (b"unexpected",)])
def test_invalid_empty_prefix_bytes_never_create_source(
    chunks: tuple[bytes, ...],
) -> None:
    # Given: exact empty state and malformed reconstruction bytes.
    saved = opened(Tail(), Sink()).snapshot(committed_prefix=Sink().prefix())
    tail = Tail()
    # When/Then: no byte acknowledgment or source creation follows refusal.
    with pytest.raises(s.SubstrateStateError):
        restored(saved, tail, Sink(), chunks)
    assert tail.factory_calls == tail.iter_calls == tail.next_calls == 0


def test_late_prefix_reader_failure_never_creates_source() -> None:
    # Given: a prefix iterator that raises at exhaustion rather than yielding bytes.
    sink, tail = Sink(), Tail()
    saved = opened(Tail(), sink).snapshot(committed_prefix=sink.prefix())

    def broken() -> Iterator[bytes]:
        raise OSError("late transcript validation failure")
        yield b"unreachable"

    # When/Then: the original concrete I/O failure stays loud, before source access.
    with pytest.raises(OSError, match="late transcript"):
        s.FeatureSubstrate.restored(
            saved,
            records_tail=tail,
            source_offset=0,
            features=features(),
            expected_binding=binding(),
            validated_prefix=saved.digest,
            canonical_chunks=broken(),
            sink=sink,
        )
    assert tail.factory_calls == 0


def test_valid_restart_invalidates_old_view_but_rejected_binding_does_not() -> None:
    # Given: a valid explicitly continuing view.
    builder = s.FeatureSubstrate((), features(), "declared-vocabulary")
    first = builder.start(binding=binding(), sink=Sink())
    # When/Then: rejected restart leaves that owner usable; accepted restart supersedes it.
    with pytest.raises(s.SubstrateStateError):
        builder.start(binding=replace(binding(), maximum_lookback=1), sink=Sink())
    assert first.snapshot(committed_prefix=Sink().prefix()).next_decision_index == 0
    builder.start(binding=binding(), sink=Sink())
    with pytest.raises(s.SubstrateStateError):
        first.snapshot(committed_prefix=Sink().prefix())


def test_existing_validate_segment_role_remains_accepted() -> None:
    # Given: the existing exact domain role, not a newly spelled variant.
    from datetime import datetime

    schedule = s.SegmentSchedule(
        (s.SegmentBoundary(datetime(2026, 1, 1, tzinfo=UTC), "declared", "validate"),)
    )
    builder = s.FeatureSubstrate((), features(), "declared-vocabulary", schedule)
    expected = replace(binding(), segments=schedule.boundaries)
    # When: an explicit walk binds that unchanged original schedule.
    walk = builder.start(binding=expected, sink=Sink())
    # Then: portable schedule remains exact, including the existing role.
    assert (
        walk.snapshot(committed_prefix=Sink().prefix()).binding.segments
        == schedule.boundaries
    )


def test_uniterated_legacy_windows_preserve_previous_report() -> None:
    # Given: an explicitly completed empty walk and a source-entry counter.
    tail = Tail()
    builder = s.FeatureSubstrate(tail, features(), "declared-vocabulary")
    list(builder.windows())
    before = builder.report()
    # When: merely obtaining another legacy generator without pulling it.
    builder.windows()
    # Then: reset/source effects remain deferred, even on the old public surface.
    assert builder.report() == before
    assert tail.factory_calls == 1


def test_bound_view_refuses_replaced_callback_before_source_effect() -> None:
    # Given: the actual bound stateless callback and a retained public builder.
    tail = Tail()
    builder = s.FeatureSubstrate(tail, features(), "declared-vocabulary")
    walk = builder.start(binding=binding(), sink=Sink())

    def replacement(bars: tuple[Bar, ...]) -> float:
        raise AssertionError("replacement must never execute")

    builder.features = FeatureSet(
        (FeatureDeclaration("declared", 20, 1, replacement),), 200
    )
    # When/Then: same metadata cannot silently adopt a different runtime callback.
    with pytest.raises(s.SubstrateStateError):
        walk.peek_next()
    assert tail.factory_calls == 0


def test_rolling_wrong_record_type_refuses_with_typed_error() -> None:
    # Given: malformed external graph with a wrongly typed rolling member.
    saved = opened(Tail(), Sink()).snapshot(committed_prefix=Sink().prefix())
    malformed = replace(saved, rolling=(None,))
    tail = Tail()
    # When/Then: no AttributeError escape or tail access at the trust boundary.
    with pytest.raises(s.SubstrateStateError):
        restored(malformed, tail, Sink())
    assert tail.factory_calls == 0


def test_legacy_arbitrary_callback_needs_no_checkpoint_copy_protocol() -> None:
    class LegacyCallback:
        def __call__(self, bars: tuple[Bar, ...]) -> float:
            raise AssertionError("empty legacy walk must not compute")

        def __deepcopy__(self, memo):
            raise AssertionError(
                "legacy callback acquired a checkpoint-copy requirement"
            )

    # Given: an arbitrary old callback, never claimed as checkpointable.
    old = FeatureSet((FeatureDeclaration("legacy", 1, 0, LegacyCallback()),), 1)
    builder = s.FeatureSubstrate((), old, "legacy")
    # When/Then: ordinary empty legacy traversal uses no serializer/copy protocol.
    assert list(builder.windows()) == []
