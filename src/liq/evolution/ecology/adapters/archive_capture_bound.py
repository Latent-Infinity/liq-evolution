"""Closed ASCII-data allowance for the existing paused archive encoder."""

from __future__ import annotations

import gc
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import ArchiveEntry, Descriptor, Genome

from .archive_codec import PAYLOAD_VERSION

if TYPE_CHECKING:
    from .archive_codec import _HeldRecord

_MAX_ASCII: Final = min(sys.maxsize, (1 << 63) - 1)


def _add(left: int, right: int) -> int:
    if not 0 <= right <= _MAX_ASCII - left:
        raise StateRefused("STATE")
    return left + right


def _text(value: str) -> int:
    if type(value) is not str:
        raise StateRefused("STATE")
    return _add(2, 12 * len(value))


def _number(value: int | float) -> int:
    if type(value) is int:
        return _add(int(value < 0), max(1, value.bit_length()))
    if type(value) is float and math.isfinite(value):
        return 32
    raise StateRefused("STATE")


def _object(fields: tuple[tuple[str, int], ...]) -> int:
    total = 2
    for index, (name, size) in enumerate(fields):
        total = _add(total, 2 if index else 0)
        total = _add(total, _add(_text(name), _add(2, size)))
    return total


def _array(tokens: tuple[int, ...]) -> int:
    total = 2
    for index, token in enumerate(tokens):
        total = _add(total, _add(2 if index else 0, token))
    return total


def _numeric_map(values: Mapping[str, float]) -> int:
    if type(values) is MappingProxyType:
        references = gc.get_referents(values)
        if len(references) != 1 or type(references[0]) is not dict:
            raise StateRefused("STATE")
        values = references[0]
    if type(values) is not dict:
        raise StateRefused("STATE")
    total = 2
    for index, (key, value) in enumerate(values.items()):
        total = _add(total, 2 if index else 0)
        total = _add(total, _add(_text(key), _add(2, _number(value))))
    return total


def _entry(entry: ArchiveEntry) -> int:
    if type(entry.genome) is not Genome or type(entry.descriptor) is not Descriptor:
        raise StateRefused("STATE")
    stamp = entry.recorded_at
    if (
        type(stamp) is not datetime
        or type(stamp.tzinfo) is not timezone
        or stamp.utcoffset() != timedelta(0)
    ):
        raise StateRefused("STATE")
    return _object(
        (
            ("agent_id", _text(entry.agent_id)),
            (
                "genome",
                _object(
                    (
                        ("genes", _numeric_map(entry.genome.genes)),
                        ("schema_version", _text(entry.genome.schema_version)),
                    )
                ),
            ),
            (
                "descriptor",
                _object(
                    (
                        ("values", _numeric_map(entry.descriptor.values)),
                        ("schema_version", _text(entry.descriptor.schema_version)),
                    )
                ),
            ),
            ("objectives", _numeric_map(entry.objectives)),
            ("recorded_at", 2 + 12 * 96),
        )
    )


def snapshot_ascii_bound(
    record: _HeldRecord,
    *,
    run_id: str,
    descriptor_schema_version: str,
    axes: Sequence[str],
) -> int:
    """Bound retained entry characters/terminators before the legacy snapshot.

    The caller holds its same-budget 32*A allowance through the snapshot's last
    borrowed consumer. Physical object/container overhead is measured separately.
    """
    bins, capacity = record.bins_per_dim, record.bin_capacity
    if (
        type(axes) not in (tuple, list)
        or type(bins) is not tuple
        or len(axes) != len(bins)
        or type(capacity) is not int
        or capacity <= 0
        or any(type(value) is not int or value <= 0 for value in bins)
    ):
        raise StateRefused("STATE")
    total = _object(
        (
            ("payload_version", _text(PAYLOAD_VERSION)),
            ("run_id", _text(run_id)),
            ("descriptor_schema_version", _text(descriptor_schema_version)),
            ("axes", _array(tuple(_text(axis) for axis in axes))),
            ("bins", _array(tuple(_number(value) for value in bins))),
            ("bin_capacity", _number(capacity)),
            ("entries", 2),
        )
    )
    occupants = record.elites()
    if type(occupants) is not list:
        raise StateRefused("STATE")
    for occupant in occupants:
        if type(occupant) is not ArchiveEntry:
            raise StateRefused("STATE")
        total = _add(total, _add(_entry(occupant), 1))
    return total
