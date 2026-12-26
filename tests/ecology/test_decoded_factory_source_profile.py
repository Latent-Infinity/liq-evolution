"""Actual ordered software admission for the reviewed optional factory capability."""

import hashlib
from pathlib import Path

import pytest

from . import test_native_capture_source_profile as profile

owned = profile.owned
REVIEWED = "d0a2b6f06adcd0db4d357741a4ef28b1211585ffaff5daa9d1b4f2868c90ddab"
STALE = "02efd72e7f416721c1c58fa5ee1bc1adbddc96347506a0cb86d57bbb5963a4c8"


def factory_source(owned):
    selected = owned.api.serializer_source_files()
    path = (
        Path(__file__).resolve().parents[3]
        / "liq-evolution/src/liq/evolution/ecology/account_factory.py"
    )
    assert len(selected) == len(owned.sources) == 29
    assert Path(selected[23]) == path
    assert hashlib.sha256(path.read_bytes()).hexdigest() == REVIEWED
    owned.sources[23] = str(path)
    owned.digests[str(path)] = REVIEWED
    return selected


def test_reviewed_factory_digest_reaches_actual_ordered_admission_success(owned):
    selected = factory_source(owned)
    assert owned.run() is None
    assert owned.api.EXPECTED_SERIALIZER_SOURCE_SHA256[23] == REVIEWED
    assert owned.calls == [*profile.BINARIES, *owned.sources]
    assert len(selected) == 29


@pytest.mark.parametrize(
    "digest", [STALE, "0" * 64, hashlib.sha256(b"owned unreviewed source").hexdigest()]
)
def test_stale_foreign_or_unreviewed_factory_stops_before_later_sources(owned, digest):
    factory_source(owned)
    owned.digests[owned.sources[23]] = digest
    with pytest.raises(owned.api.StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls == [*profile.BINARIES, *owned.sources[:24]]
    assert not set(owned.sources[24:]) & set(owned.calls)


@pytest.mark.parametrize("side", ["table", "actual"])
def test_factory_table_and_source_mixed_generations_refuse_at_original_row(owned, side):
    factory_source(owned)
    if side == "table":
        table = list(owned.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"])
        table[23] = STALE
        owned.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = tuple(table)
    else:
        owned.digests[owned.sources[23]] = STALE
    with pytest.raises(owned.api.StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls == [*profile.BINARIES, *owned.sources[:24]]


@pytest.mark.parametrize("fault", ["omitted", "swapped", "duplicate"])
def test_factory_slot_omission_or_order_substitution_refuses_precisely(owned, fault):
    factory_source(owned)
    if fault == "omitted":
        owned.sources.pop(23)
    elif fault == "swapped":
        owned.sources[23], owned.sources[24] = owned.sources[24], owned.sources[23]
    else:
        owned.sources[23] = owned.sources[22]
    with pytest.raises(owned.api.StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls == [
        *profile.BINARIES,
        *(owned.sources[:24] if fault != "omitted" else ()),
    ]
