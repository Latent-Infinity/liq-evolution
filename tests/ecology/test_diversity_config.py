"""Runtime diversity validation does not evaluate the public lazy type alias."""

from dataclasses import asdict, replace
from typing import Never, get_args

import pytest

from liq.evolution.ecology import config
from tests.support.record_trace import turnover


class _UnreadAlias:
    @property
    def __value__(self) -> Never:
        pytest.fail("configuration validation evaluated the lazy type alias")


@pytest.fixture
def unread_alias(monkeypatch: pytest.MonkeyPatch) -> config.EcologyConfig:
    baseline = config.EcologyConfig(run_id="named", turnover=turnover())
    monkeypatch.setattr(config, "DiversityRecord", _UnreadAlias())
    return baseline


def test_public_diversity_alias_retains_its_declared_values() -> None:
    # Given the public type declaration, when inspected, then its domain is unchanged.
    assert get_args(config.DiversityRecord.__value__) == ("none", "record_only")


@pytest.mark.parametrize("mode", ["none", "record_only"])
def test_declared_modes_are_preserved_without_alias_evaluation(
    unread_alias: config.EcologyConfig, mode: str
) -> None:
    # Given a valid configuration with turnover and an unreadable alias.
    # When a declared diversity mode is selected, then it is retained exactly.
    configured = replace(unread_alias, diversity_record=mode)
    assert configured.diversity_record == mode
    assert asdict(configured)["diversity_record"] == mode


@pytest.mark.parametrize(
    "mode", ["", "None", "record-only", "on", None, True, 1, b"none", []]
)
def test_unknown_modes_keep_the_exact_refusal_without_alias_evaluation(
    unread_alias: config.EcologyConfig, mode: str | int | bytes | list[str] | None
) -> None:
    # Given a valid baseline and a mode outside the declared domain.
    # When validation refuses it, then its existing error text is retained.
    with pytest.raises(ValueError) as found:
        replace(unread_alias, diversity_record=mode)
    assert str(found.value) == (
        f"diversity_record {mode!r} is not one of ['none', 'record_only']"
    )


def test_record_only_still_requires_turnover_without_alias_evaluation(
    unread_alias: config.EcologyConfig,
) -> None:
    # Given the declared record mode without a turnover configuration.
    # When configuration is constructed, then the existing turnover refusal applies.
    with pytest.raises(ValueError, match="without a turnover configuration"):
        config.EcologyConfig(run_id="named", diversity_record="record_only")


def test_diversity_refusal_precedes_later_configuration_checks(
    unread_alias: config.EcologyConfig,
) -> None:
    # Given both an unknown mode and an unsupported record discontinuity.
    # When both are supplied, then diversity validation retains its existing order.
    with pytest.raises(ValueError) as found:
        replace(
            unread_alias, diversity_record="on", record_carries_across_segments=False
        )
    assert (
        str(found.value)
        == "diversity_record 'on' is not one of ['none', 'record_only']"
    )
