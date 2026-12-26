"""The bound on births a walk of a given length can make, against the triggers that fire."""

from __future__ import annotations

import pytest

from liq.evolution.ecology.config import TurnoverConfig, maximum_births


def _turnover(replacement_count: int, trigger_period: int) -> TurnoverConfig:
    return TurnoverConfig(
        band_lower=100,
        band_upper=120,
        replacement_count=replacement_count,
        trigger_period=trigger_period,
        minimum_age=2,
        replacement_window=trigger_period,
        maximum_replaced_fraction=0.9,
        fitness_window=8,
        parents_per_birth=2,
        inheritance="baldwinian",
        admission_redraws=1,
        seed=1,
    )


@pytest.mark.parametrize("replacement_count", [1, 2, 7, 9])
@pytest.mark.parametrize("trigger_period", [1, 2, 5, 13])
def test_the_bound_holds_every_birth_any_span_of_bars_can_see(
    replacement_count: int, trigger_period: int
) -> None:
    turnover = _turnover(replacement_count, trigger_period)
    for windows in (1, 2, 4, 5, 6, 12, 13, 14, 60, 779):
        # Births replace deaths one for one, each trigger kills at most replacement_count.
        for start in range(0, 2 * trigger_period + 1):
            triggers = sum(turnover.fires(i) for i in range(start, start + windows))
            assert maximum_births(windows, turnover) >= replacement_count * triggers


def test_the_bound_is_exactly_the_demonstration_walks_trigger_count() -> None:
    assert maximum_births(779, _turnover(2, 5)) == 2 * 156


def test_a_walk_with_no_bars_can_make_no_births() -> None:
    assert maximum_births(0, _turnover(2, 5)) == 0
