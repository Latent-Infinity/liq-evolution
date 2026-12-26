"""Each declared annotation shape admits exactly the values it describes.

The values are declared literals; nothing here is market data.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, Any, Literal

import pytest

from liq.evolution.ecology.adapters.native_account_capture_shape import check_hint
from liq.evolution.ecology.checkpoint_state import StateRefused

type Alias = tuple[int, ...]

ADMITTED: list[tuple[object, object, bool]] = [
    (Alias, (1,), False),
    (Annotated[int, "note"], 1, False),
    (int | str, "a", False),
    (Literal["a", 2], 2, False),
    (dict[str, float], {"a": 1.5}, False),
    (Mapping[str, float], MappingProxyType({"a": 1}), False),
    (tuple[int, str], (1, "a"), False),
    (tuple[int, ...], (1, 2), False),
    (list[int], [1, 2], False),
    (float, 3, False),
    (float, 2.5, False),
    (Path, Path("x"), False),
    (bool, True, False),
    (Any, None, False),
    (Any, {"a": [1, "b", 2.0, None, True]}, False),
    (Any, (1, 2), True),
    (Any, [(1, 2)], True),
]


@pytest.mark.parametrize("hint,value,rng", ADMITTED)
def test_a_value_the_annotation_describes_is_admitted(
    hint: object, value: object, rng: bool
) -> None:
    check_hint(hint, value, rng=rng)


REFUSED: list[tuple[str, object, object, bool]] = [
    ("alias target", Alias, [1], False),
    ("annotated target", Annotated[int, "note"], "1", False),
    ("no union option", int | str, 1.5, False),
    ("literal value", Literal["a", 2], "b", False),
    ("literal type", Literal[1], True, False),
    ("mapping type", dict[str, float], [("a", 1.0)], False),
    ("mapping subclass", dict[str, float], type("D", (dict,), {})(), False),
    ("mapping key", dict[str, float], {1: 1.0}, False),
    ("mapping value", dict[str, float], {"a": "x"}, False),
    ("sequence type", list[int], (1,), False),
    ("tuple length", tuple[int, str], (1,), False),
    ("tuple element", tuple[int, str], (1, 2), False),
    ("variadic element", tuple[int, ...], (1, "a"), False),
    ("float type", float, "1.0", False),
    ("float bool", float, True, False),
    ("float integer range", float, 1 << 64, False),
    ("float nan", float, float("nan"), False),
    ("float inf", float, float("inf"), False),
    ("path type", Path, PurePosixPath("x"), False),
    ("exact type", int, True, False),
    ("any nonfinite", typing.Any, float("nan"), False),
    ("any key type", typing.Any, {1: 1}, False),
    ("any child", typing.Any, {"a": object()}, False),
    ("any tuple without rng", typing.Any, (1,), False),
    ("any list child", typing.Any, [object()], False),
    ("any rng tuple child", typing.Any, (object(),), True),
    ("any object", typing.Any, object(), False),
]


@pytest.mark.parametrize(
    "case,hint,value,rng", REFUSED, ids=[case for case, *_ in REFUSED]
)
def test_a_value_outside_the_annotation_is_refused_as_state(
    case: str, hint: object, value: object, rng: bool
) -> None:
    with pytest.raises(StateRefused) as caught:
        check_hint(hint, value, rng=rng)
    assert caught.value.reason == "STATE"
