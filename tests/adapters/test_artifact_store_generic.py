"""Generic artifacts round-trip through the store bridge, or fail as the payload dictates."""

from __future__ import annotations

import json

import pytest

from liq.evolution.adapters.artifact_store import LiqStoreEvolutionArtifactStore
from tests.adapters.test_artifact_store_bridge import _MemoryBackend


class _Dumpable:
    def model_dump(self) -> dict[str, int]:
        return {"answer": 42}


class _Payloaded:
    payload = {"kind": "declared"}


def _bridge() -> tuple[LiqStoreEvolutionArtifactStore, _MemoryBackend]:
    backend = _MemoryBackend()
    return LiqStoreEvolutionArtifactStore(backend=backend), backend


@pytest.mark.parametrize(
    "artifact,expected",
    [
        (_Dumpable(), {"answer": 42}),
        (_Payloaded(), {"payload": {"kind": "declared"}}),
        (7, {"artifact": "7"}),
    ],
    ids=["model_dump", "payload", "plain"],
)
def test_a_generic_artifact_loads_back_the_payload_it_was_saved_with(
    artifact: object, expected: dict
) -> None:
    bridge, _ = _bridge()
    bridge.save_artifact("generic-1", artifact)
    assert bridge.load_artifact("generic-1") == expected


def test_a_missing_artifact_loads_as_none() -> None:
    assert _bridge()[0].load_artifact("absent") is None


def test_bytes_that_are_no_artifact_at_all_surface_the_json_error() -> None:
    bridge, backend = _bridge()
    backend.put(bridge._artifact_key("generic-2"), b"not json")
    with pytest.raises(json.JSONDecodeError):
        bridge.load_artifact("generic-2")
