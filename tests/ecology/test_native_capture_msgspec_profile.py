"""Msgspec profile admission on owned facts, never actual codec or live admission."""

import hashlib
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest

from . import test_native_capture_source_profile as profile_cases

owned = profile_cases.owned
UTILS = "0e50dee5699999112139e3752be6491a4f0253142c7f977618bdff677a555aae"
CORE = "07818f25153e88a71dca3390c1149b3e7cb149239954b68e7879b8a47eaea050"
OLD_CORE = "79ed5b7d9b6778cee7f10dbdc149e3ecccd4552c06e60572144ad89121ac2428"


@pytest.fixture
def selected(owned):
    from msgspec import _utils

    from liq.evolution.ecology.adapters import native_account_capture_measure as measure

    path = _utils.get_dataclass_info.__code__.co_filename
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == UTILS
    facts = dict(vars(measure))
    facts["msgspec_utils"] = SimpleNamespace(**vars(_utils))
    producer = FunctionType(measure.serializer_source_files.__code__, facts)
    sources = producer()
    owned.sources[:] = sources
    owned.digests.update(
        zip(sources[:28], owned.api.EXPECTED_SERIALIZER_SOURCE_SHA256[:28], strict=True)
    )
    owned.digests[path] = UTILS
    owned.digests["/owned/msgspec._core"] = CORE
    owned.modules["msgspec"].__version__ = "0.22.0"
    owned.facts["serializer_source_files"] = producer
    before = owned.api._admitted_runtime.cache_info()
    yield SimpleNamespace(
        admission=owned, producer=producer, facts=facts, sources=sources, utility=path
    )
    assert owned.api._admitted_runtime.cache_info() == before


def reads(sources):
    return [*profile_cases.BINARIES, *sources]


def test_selected022_pair_and_actual_collector_reach_complete_ordered_loop(selected):
    admission = selected.admission
    assert admission.run() is None
    assert len(selected.sources) == 29 and selected.sources[28] == selected.utility
    assert admission.api.EXPECTED_SERIALIZER_SOURCE_SHA256[28] == UTILS
    assert admission.calls == reads(selected.sources)


@pytest.mark.parametrize(
    "version,image,stop",
    [
        ("0.20.0", OLD_CORE, 0),
        ("0.20.0", CORE, 0),
        ("0.22.0", OLD_CORE, 5),
        ("0.22.0", "0" * 64, 5),
    ],
)
def test_old_crossed_or_foreign_pair_refuses_at_unchanged_stage(
    selected, version, image, stop
):
    admission = selected.admission
    admission.modules["msgspec"].__version__ = version
    admission.digests["/owned/msgspec._core"] = image
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == list(profile_cases.BINARIES)[:stop]


@pytest.mark.parametrize(
    "digest",
    ["0" * 64, "aa6e8036f1f0a5e1e3e853899c660bb3bf84e23723ecce38a2a649e4d724cfb8"],
)
def test_foreign_or_different_reviewed_helper_digest_refuses_at28(selected, digest):
    admission = selected.admission
    admission.digests[selected.utility] = digest
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == reads(selected.sources)


def test_selector_follows_fixed_dataclass_info_code_not_module_file(selected):
    admission = selected.admission
    foreign = "/owned/foreign-msgspec-utils.py"
    selected.facts["msgspec_utils"].get_dataclass_info = SimpleNamespace(
        __code__=SimpleNamespace(co_filename=foreign)
    )
    changed = selected.producer()
    assert len(changed) == 29 and changed[:28] == selected.sources[:28]
    assert changed[28] == foreign
    admission.digests[foreign] = "0" * 64
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == reads(changed)


@pytest.mark.parametrize(
    "fault,stop", [("omitted", None), ("duplicate", 28), ("reordered", 27)]
)
def test_utility_selector_count_and_position_are_mandatory(selected, fault, stop):
    admission = selected.admission
    sources = list(selected.producer())
    if fault == "omitted":
        sources.pop(28)
    elif fault == "duplicate":
        sources[28] = sources[27]
    else:
        assert fault == "reordered"
        sources[27], sources[28] = sources[28], sources[27]
    admission.facts["serializer_source_files"] = lambda: tuple(sources)
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == reads([] if stop is None else sources[: stop + 1])


@pytest.mark.parametrize("missing", ["table", "producer"])
def test_no_half_update_can_admit_the_appended_utility(selected, missing):
    admission = selected.admission
    target = (*admission.api.EXPECTED_SERIALIZER_SOURCE_SHA256[:28], UTILS)
    sources = (*selected.sources[:28], selected.utility)
    admission.facts["EXPECTED_SERIALIZER_SOURCE_SHA256"] = (
        target[:28] if missing == "table" else target
    )
    admission.facts["serializer_source_files"] = lambda: (
        sources if missing == "table" else sources[:28]
    )
    with pytest.raises(admission.api.StateRefused, match="PROVENANCE"):
        admission.run()
    assert admission.calls == list(profile_cases.BINARIES)
