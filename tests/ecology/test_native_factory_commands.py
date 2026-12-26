"""The native factory commands only the owners it made, in the lifecycle they are in.

Nothing here is market data: the owner is created unpriced at a declared instant
and no bar is ever supplied.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from liq.evolution.ecology.account_origin import (
    ActingPoint,
    DepartureOrigin,
    LearnedOrigin,
    WholeParent,
)
from liq.evolution.ecology.adapters.native_account_factory import NativeAccountFactory
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import Bar
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_native_account_metadata import _fresh_native_input


def _made():  # noqa: ANN202
    binding, supplied = _fresh_native_input()
    factory = NativeAccountFactory(
        binding.cost_presentation, binding.context, supplied.config, binding.fx_rates
    )
    return (
        factory,
        binding,
        factory.create(binding.opening, clock=binding.opening_clock),
    )


def _point(start: datetime) -> ActingPoint:
    bar = Bar("state-only", start, start + timedelta(minutes=1), 1, 1, 1, 1, 1)
    return ActingPoint(
        bar,
        0,
        0,
        bar.period_end,
        bar.period_end + timedelta(minutes=1),
        False,
        binding_hash(),
        {},
        WholeParent(),
    )


def binding_hash() -> str:
    return _fresh_native_input()[0].context.source_hash


def test_an_account_of_another_profile_is_refused_as_profile() -> None:
    factory, binding, _ = _made()
    legacy = _accounts()._accounts[_accounts().population.agent_ids()[0]]
    stamp = binding.first_period_start or datetime(2026, 1, 1, tzinfo=UTC)
    origin = DepartureOrigin(0, stamp, 1, 0, binding.owner_id, 0)
    with pytest.raises(StateRefused) as caught:
        factory.depart(legacy, origin=origin)
    assert caught.value.reason == "PROFILE"
    learned = LearnedOrigin(0, stamp, 1, 0, binding.owner_id, 0)
    with pytest.raises(StateRefused) as caught:
        factory.queue(legacy, None, origin=learned)
    assert caught.value.reason == "PROFILE"


def test_advancing_in_the_wrong_lifecycle_is_refused_before_any_bar_is_priced() -> None:
    factory, binding, owner = _made()
    assert binding.first_period_start is not None
    with pytest.raises(StateRefused) as caught:
        factory.advance(owner, _point(binding.first_period_start), closing=True)
    assert caught.value.reason == "STATE"
