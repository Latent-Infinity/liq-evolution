"""Nonfinancial formatting controls for archive serialization allowances."""

import gc
import importlib
import math
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, tzinfo
from types import MappingProxyType, ModuleType

import pytest

from liq.evolution.ecology.adapters import archive_codec
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import ArchiveEntry, Descriptor, Genome


def _api() -> ModuleType:
    return importlib.import_module(
        "liq.evolution.ecology.adapters.archive_capture_bound"
    )


@dataclass(slots=True)
class Held:
    """A public metadata record whose read counter is intentionally mutable."""

    entries: tuple[ArchiveEntry, ...]
    bins_per_dim: tuple[int, ...] = (11,)
    bin_capacity: int = 1
    reads: int = 0

    def elites(self) -> list[ArchiveEntry]:
        self.reads += 1
        return list(self.entries)


def _entry(label: str = "metadata", number: int | float = 0.5) -> ArchiveEntry:
    return ArchiveEntry(
        label,
        Genome(MappingProxyType({label: number}), label),
        Descriptor(MappingProxyType({label: number}), label),
        MappingProxyType({label: number}),
        datetime(2000, 1, 1, tzinfo=UTC),
    )


def _bound(record: Held, label: str = "metadata") -> int:
    return _api().snapshot_ascii_bound(
        record, run_id=label, descriptor_schema_version=label, axes=(label,)
    )


def _forbidden(*_args, **_kwargs):
    raise AssertionError("archive count invoked serialization or user mapping code")


@pytest.mark.parametrize("populated", [False, True])
def test_bound_reads_public_elites_once_without_serialization(
    populated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _api()
    record = Held((_entry(),) if populated else ())
    with monkeypatch.context() as traps:
        traps.setattr(archive_codec, "encode_entry", _forbidden)
        traps.setattr(archive_codec, "persisted", _forbidden)
        traps.setattr(archive_codec.json, "dumps", _forbidden)
        assert _bound(record) > 0
    assert record.reads == 1
    monkeypatch.setattr(api, "_MAX_ASCII", 1)
    with pytest.raises(StateRefused, match="STATE"):
        _bound(record)
    assert record.reads == 1


@pytest.mark.parametrize(
    "label",
    ["", '"\\\n\x00', "é漢😀", "\ud800", "\udc00"],
    ids=["empty", "control", "unicode", "high-surrogate", "low-surrogate"],
)
@pytest.mark.parametrize(
    "number",
    [0, -(1 << 4096), sys.float_info.max, -sys.float_info.max, 5e-324],
    ids=["zero", "large-integer", "maximum", "negative-maximum", "subnormal"],
)
def test_bound_covers_actual_ascii_output_and_terminators(
    label: str, number: int | float
) -> None:
    entries = (_entry(label, number), _entry(label + "next", number))
    actual = tuple(archive_codec.encode_entry(entry) for entry in entries)
    assert all(text.isascii() for text in actual)
    assert _bound(Held(entries), label) >= sum(len(text) + 1 for text in actual)


def test_count_preserves_legacy_envelope_bytes_and_entry_order() -> None:
    legacy = importlib.import_module(archive_codec.__name__)
    record = Held((_entry("second"), _entry("first")))
    before = legacy.persisted(
        record,
        run_id="metadata",
        descriptor_schema_version="metadata",
        axes=("metadata",),
    )
    assert _bound(record) >= sum(len(text) + 1 for text in before.entries)
    after = legacy.persisted(
        record,
        run_id="metadata",
        descriptor_schema_version="metadata",
        axes=("metadata",),
    )
    assert before == after
    assert after.entries == tuple(
        archive_codec.encode_entry(entry) for entry in record.entries
    )


class TrapMapping(Mapping[str, float]):
    def __getitem__(self, key: str) -> float:
        return _forbidden()

    def __iter__(self) -> Iterator[str]:
        return _forbidden()

    def __len__(self) -> int:
        return _forbidden()

    def __repr__(self) -> str:
        return _forbidden()


class TrapDict(dict[str, float]):
    __iter__ = _forbidden
    __getitem__ = _forbidden
    __len__ = _forbidden
    __repr__ = _forbidden
    items = _forbidden
    keys = _forbidden


@pytest.mark.parametrize(
    "mapping",
    [
        TrapMapping(),
        TrapDict(),
        MappingProxyType(TrapMapping()),
        MappingProxyType(TrapDict()),
        MappingProxyType(MappingProxyType({})),
    ],
)
def test_unsupported_map_never_invokes_wrapped_user_methods(mapping) -> None:
    entry = _entry()
    entry = replace(entry, genome=replace(entry.genome, genes=mapping))
    with pytest.raises(StateRefused, match="STATE"):
        _bound(Held((entry,)))


@pytest.mark.parametrize("values", [{}, {"metadata": 0.5}])
def test_exact_dict_and_its_proxy_have_equivalent_sufficient_count(
    values: dict[str, float],
) -> None:
    entry = _entry()
    plain = replace(entry, genome=replace(entry.genome, genes=values))
    proxied = replace(
        entry, genome=replace(entry.genome, genes=MappingProxyType(values))
    )
    assert _bound(Held((plain,))) == _bound(Held((proxied,)))


@pytest.mark.parametrize("value", [True, math.nan, math.inf, -math.inf, "not numeric"])
def test_unsupported_or_nonfinite_number_refuses_before_encoding(
    value, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = replace(_entry(), objectives={"metadata": value})
    monkeypatch.setattr(archive_codec, "encode_entry", _forbidden)
    with pytest.raises(StateRefused, match="STATE"):
        _bound(Held((entry,)))


class TrapText(str):
    __len__ = _forbidden
    __repr__ = _forbidden


class TrapInteger(int):
    bit_length = _forbidden
    __repr__ = _forbidden


class TrapFloat(float):
    __float__ = _forbidden
    __repr__ = _forbidden


@pytest.mark.parametrize(
    "value",
    [TrapText("metadata"), TrapInteger(1), TrapFloat(0.5)],
    ids=["text-subclass", "integer-subclass", "float-subclass"],
)
def test_scalar_subclasses_refuse_without_hooks(value) -> None:
    entry = replace(_entry(), objectives={"metadata": value})
    with pytest.raises(StateRefused, match="STATE"):
        _bound(Held((entry,)))


class TrapClock(datetime):
    isoformat = _forbidden
    utcoffset = _forbidden


class TrapTimezone(tzinfo):
    utcoffset = _forbidden


@pytest.mark.parametrize(
    "stamp",
    [TrapClock(2000, 1, 1, tzinfo=UTC), datetime(2000, 1, 1, tzinfo=TrapTimezone())],
    ids=["datetime-subclass", "timezone-hook"],
)
def test_unsupported_clock_refuses_without_datetime_callbacks(stamp: datetime) -> None:
    entry = _entry()
    object.__setattr__(entry, "recorded_at", stamp)
    with pytest.raises(StateRefused, match="STATE"):
        _bound(Held((entry,)))


@pytest.mark.parametrize("fault", ["occupant", "genome", "descriptor", "key", "schema"])
def test_wrong_closed_archive_shape_refuses_before_serialization(
    fault: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry, record = _entry(), Held(())
    if fault == "occupant":
        monkeypatch.setattr(Held, "elites", lambda _self: ["not an entry"])
    else:
        if fault == "genome":
            entry = replace(entry, genome=None)
        elif fault == "descriptor":
            entry = replace(entry, descriptor=None)
        elif fault == "key":
            entry = replace(entry, objectives={1: 0.5})
        else:
            entry = replace(
                entry, genome=replace(entry.genome, schema_version=TrapText("metadata"))
            )
        record.entries = (entry,)
    with pytest.raises(StateRefused, match="STATE"):
        _bound(record)


@pytest.mark.parametrize("referents", [[], [{}, {}], [TrapMapping()]])
def test_unexpected_proxy_traversal_shape_refuses_without_mapping_callbacks(
    referents, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gc, "get_referents", lambda _value: referents)
    with pytest.raises(StateRefused, match="STATE"):
        _bound(Held((_entry(),)))


def test_proxy_audit_refusal_propagates_in_isolated_nonfinancial_child() -> None:
    script = """import sys
from tests.ecology.test_archive_capture_bound import Held, _entry, _bound
entry = _entry()
def refuse(event, arguments):
    if event == 'gc.get_referents':
        raise PermissionError('audit refusal')
sys.addaudithook(refuse)
try:
    _bound(Held((entry,)))
except PermissionError:
    print('audit refusal preserved')
else:
    raise AssertionError('audit refusal was suppressed')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "audit refusal preserved"


def test_adapter_forwards_bound_without_snapshot_or_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from liq.evolution.ecology.adapters.array_genome import ArrayGenomePopulation
    from tests.facts.test_agent_state import _founded

    api = _api()
    population = ArrayGenomePopulation(
        state=_founded(), descriptor_schema_version="metadata"
    )
    calls = []

    def counted(record, **settings):
        calls.append((record, settings))
        return 17

    monkeypatch.setattr(api, "snapshot_ascii_bound", counted)
    monkeypatch.setattr(population, "snapshot", _forbidden)
    monkeypatch.setattr(population, "persisted", _forbidden)
    assert population.snapshot_ascii_bound("metadata-run") == 17
    assert len(calls) == 1 and calls[0][0] is population.archive
    assert calls[0][1] == {
        "run_id": "metadata-run",
        "descriptor_schema_version": "metadata",
        "axes": population._axes,
    }
