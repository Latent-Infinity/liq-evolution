"""Scalar byte counts and independent fixed-schema expectations for native capture."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, assert_never
from uuid import UUID

from pydantic_core import TzInfo

from liq.evolution.ecology.checkpoint_state import StateRefused

_MAX: Final = min(sys.maxsize, (1 << 63) - 1)


@dataclass(frozen=True, slots=True)
class _Size:
    packed: int
    utf8: int
    characters: int
    ascii_json: int
    kind: int = 1
    hook_peak: int = 0
    request_ascii: int = 0
    cache_bytes: int = 0
    scalar_peak: int = 0
    request_storage: int = 0
    sort_peak: int = 0

    def __post_init__(self) -> None:
        if any(
            not 0 <= n <= _MAX
            for n in (
                self.packed,
                self.utf8,
                self.characters,
                self.ascii_json,
                self.hook_peak,
                self.request_ascii,
                self.cache_bytes,
                self.scalar_peak,
                self.request_storage,
                self.sort_peak,
            )
        ):
            raise StateRefused("STATE")

    @property
    def string_storage(self) -> int:
        return self.characters * self.kind


def _utf8_writer_peak(characters: int, kind: int) -> int:
    # Valid strict UTF8 allocates worst-width input once; its512-byte inline array remains.
    requested = characters * (2 if kind == 1 else 3 if kind == 2 else 4)
    return 512 + (requested + 1 if requested > 512 else 0)


def _text(value: str) -> _Size:
    utf8 = characters = ascii_json = 2
    packed, kind = (5, 1)
    for character in value:
        point = ord(character)
        if point < 32:
            utf8 += 6
            characters += 6
            ascii_json += 6
            packed += 1
        elif character in ('"', "\\"):
            utf8 += 2
            characters += 2
            ascii_json += 2
            packed += 1
        else:
            width = 1 + (point > 127) + (point > 2047) + (point > 65535)
            escaped = 1 if point < 127 else 6 if point <= 65535 else 12
            utf8 += escaped
            characters += escaped
            packed += width
            ascii_json += escaped
            kind = max(kind, 1 if point <= 255 else 2 if point <= 65535 else 4)
    return _Size(
        packed,
        utf8,
        characters,
        ascii_json,
        kind,
        cache_bytes=packed - 4 if any(ord(c) > 127 for c in value) else 0,
        scalar_peak=_utf8_writer_peak(len(value), kind)
        if any(ord(c) > 127 for c in value)
        else 0,
    )


def _decimal(value: Decimal) -> _Size:
    if not value.is_finite():
        raise StateRefused("STATE")
    extra = value.__sizeof__() - Decimal.__basicsize__
    if extra < 0 or extra % 8:
        raise StateRefused("STATE")
    digits = 1 if value.is_zero() else 19 * max(4, extra // 8)
    adjusted = value.adjusted()
    power, power_digits = abs(adjusted), 1
    while power >= 10:
        power //= 10
        power_digits += 1
    if -6 <= adjusted < 0:
        width = digits - adjusted + 1
    elif adjusted == 0:
        width = digits + 1
    else:
        width = max(digits + 3 + power_digits, digits + 1 if adjusted < digits else 0)
    width += value.is_signed()
    c_buffer = max(digits, width) + 26
    return _Size(
        5 + width, width + 2, width + 2, width + 2, scalar_peak=c_buffer + width + 1
    )


def _join(parts: Iterable[_Size]) -> _Size:
    packed, utf8, characters, ascii_json, kind = (5, 2, 2, 2, 1)
    hook = request = count = cache = scalar = request_storage = sort = 0
    for part in parts:
        packed += part.packed
        utf8 += part.utf8
        characters += part.characters
        ascii_json += part.ascii_json
        count += 1
        kind = max(kind, part.kind)
        hook = max(hook, part.hook_peak)
        request = max(request, part.request_ascii)
        cache += part.cache_bytes
        scalar = max(scalar, part.scalar_peak)
        request_storage = max(request_storage, part.request_storage)
        sort = max(sort, part.sort_peak)
    separator = max(0, count - 1)
    return _Size(
        packed,
        utf8 + separator,
        characters + separator,
        ascii_json + separator,
        kind,
        hook,
        request,
        cache,
        scalar,
        request_storage,
        sort,
    )


type _Scalar = None | bool | int | float | str | Decimal | datetime | UUID | Path
type _Mode = Literal["native", "json", "python", "local"]


def _scalar(value: _Scalar, mode: _Mode) -> _Size:
    match value:
        case None:
            return _Size(1, 4, 4, 4)
        case bool():
            return _Size(1, 5, 5, 5)
        case int():
            if not -(1 << 63) <= value < 1 << 64:
                raise StateRefused("STATE")
            magnitude, width = (abs(value), 1 + (value < 0))
            while magnitude >= 10:
                magnitude //= 10
                width += 1
            return _Size(9, max(32, width), max(32, width), max(32, width))
        case float():
            if not math.isfinite(value):
                raise StateRefused("STATE")
            return _Size(9, 32, 32, 32)
        case str():
            return _text(value)
        case Decimal():
            return _decimal(value)
        case datetime():
            zone = value.tzinfo
            if type(zone) is not timezone and type(zone) is not TzInfo:
                raise StateRefused("CLOCK")
            if value.utcoffset() != timedelta(0):
                raise StateRefused("CLOCK")
            return _Size(
                15 if mode == "native" else 47,
                44,
                44,
                44,
                scalar_peak=3 * 42 + 1,
            )
        case UUID():
            return _Size(41, 38, 38, 38, scalar_peak=222)
        case Path():
            if not value.parts:
                return _text(".")
            result = _join(_text(part) for part in value.parts)
            return _Size(
                result.packed,
                result.utf8,
                result.characters,
                result.ascii_json,
                result.kind,
                cache_bytes=result.packed if result.cache_bytes else 0,
                scalar_peak=2 * result.string_storage
                + result.packed
                + 1
                + (
                    _utf8_writer_peak(result.characters, result.kind)
                    if result.cache_bytes
                    else 0
                ),
            )
        case unreachable:
            assert_never(unreachable)
