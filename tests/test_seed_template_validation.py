"""A seed template is admitted whole or refused with one exact message."""

from __future__ import annotations

import re
from typing import Any

import pytest

from liq.evolution.seed_catalog._core import SeedTemplateRole, StrategySeedTemplate


def _build(**changes: Any) -> StrategySeedTemplate:
    fields: dict[str, Any] = {
        "name": "declared",
        "description": "a declared template",
        "builder": lambda: None,
    }
    return StrategySeedTemplate(**(fields | changes))


def test_a_declared_template_is_normalised_on_construction() -> None:
    template = _build(block_role=SeedTemplateRole.expert.value, turnover_expectation=1)
    assert template.block_role is SeedTemplateRole.expert
    assert template.turnover_expectation == 1.0
    assert isinstance(template.turnover_expectation, float)


@pytest.mark.parametrize(
    "changes,error,message",
    [
        ({"name": " "}, ValueError, "template name must be a non-empty string"),
        ({"name": 3}, ValueError, "template name must be a non-empty string"),
        (
            {"description": ""},
            ValueError,
            "template description must be a non-empty string",
        ),
        ({"builder": "not callable"}, TypeError, "template builder must be callable"),
        ({"block_role": "nope"}, ValueError, "template block_role must be one of"),
        (
            {"block_role": 3},
            TypeError,
            "template block_role must be a SeedTemplateRole",
        ),
        ({"arity": 0}, ValueError, "template arity must be a positive integer"),
        ({"arity": 1.5}, ValueError, "template arity must be a positive integer"),
        (
            {"arity": 2},
            ValueError,
            "template arity must match expected_inputs length: 2 != 1",
        ),
        (
            {"turnover_expectation": "high"},
            TypeError,
            "template turnover_expectation must be numeric when set",
        ),
        (
            {"turnover_expectation": float("nan")},
            ValueError,
            "template turnover_expectation must be finite",
        ),
        (
            {"turnover_expectation": 1.5},
            ValueError,
            r"template turnover_expectation must be in \[0, 1\]",
        ),
    ],
)
def test_an_inconsistent_template_is_refused_with_its_message(
    changes: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=re.compile(f"^{message}")):
        _build(**changes)
