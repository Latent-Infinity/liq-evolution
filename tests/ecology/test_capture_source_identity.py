"""Capture checks inspect selected metadata owners without consuming inputs."""

from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from liq.evolution.ecology import substrate as s
from tests.ecology.test_substrate_checkpoint import binding, features


@dataclass(frozen=True, slots=True)
class Records:
    label: str = "metadata"

    def __iter__(self) -> Iterator[s.BarRecord]:
        raise AssertionError("capture identity advanced source")


@dataclass(frozen=True, slots=True)
class Sink:
    label: str = "metadata"

    def append(self, encoded_record: bytes) -> None:
        raise AssertionError("capture identity appended bytes")


@pytest.mark.parametrize("iterator_started", [False, True])
def test_capture_requires_exact_original_records_and_sink_without_work(
    iterator_started: bool,
) -> None:
    records, sink = Records(), Sink()
    owner = s.FeatureSubstrate(records, features(), "declared-vocabulary")
    walk = owner.start(binding=binding(), sink=sink)
    if iterator_started:
        walk._iterator = iter(())
    before = vars(walk).copy()
    walk.require_capture_source(records, sink)
    assert vars(walk) == before
    for other_records, other_sink in ((Records(), sink), (records, Sink())):
        assert other_records == records and other_sink == sink
        with pytest.raises(s.SubstrateStateError, match="CAPTURE"):
            walk.require_capture_source(other_records, other_sink)
        assert vars(walk) == before


def test_capture_refuses_unbound_walk_without_touching_records_or_sink() -> None:
    records, sink = Records(), Sink()
    owner = s.FeatureSubstrate(records, features(), "declared-vocabulary")
    walk = s.SubstrateWalk(owner, records, None, sink)
    with pytest.raises(s.SubstrateStateError, match="CAPTURE"):
        walk.require_capture_source(records, sink)


@pytest.mark.parametrize("lifecycle", ["busy", "superseded", "configuration"])
def test_capture_preserves_existing_lifecycle_refusals(lifecycle: str) -> None:
    records, sink = Records(), Sink()
    owner = s.FeatureSubstrate(records, features(), "declared-vocabulary")
    walk = owner.start(binding=binding(), sink=sink)
    if lifecycle == "busy":
        walk._busy = True
        reason = "already in progress"
    elif lifecycle == "superseded":
        owner.start(binding=binding(), sink=sink)
        reason = "superseded"
    else:
        owner.feature_schema_version = "changed"
        reason = "structure differs"
    with pytest.raises(s.SubstrateStateError, match=reason):
        walk.require_capture_source(Records(), Sink())
