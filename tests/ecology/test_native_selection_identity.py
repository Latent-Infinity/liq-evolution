"""Identity of the actual native selection, without market or order activity."""

from dataclasses import replace

import pytest

from liq.evolution.ecology.account_factory import NativeAccounts
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.population_accounts import PopulationAccounts
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_native_dispatch import EmptySource

pytest_plugins = ("tests.ecology.test_native_dispatch",)


def _bound(selected: NativeAccounts) -> PopulationAccounts:
    ordinary = _accounts()
    owner = PopulationAccounts.__new__(PopulationAccounts)
    owner._bind(
        selected.population,
        instrument=ordinary.instrument,
        sizer=ordinary.sizer,
        simulator=selected.factory.presentation,
        opening_equity=ordinary.opening_equity,
        native=selected,
    )
    return owner


def test_actual_native_selection_is_accepted_without_source_or_state_work(
    selected: NativeAccounts,
) -> None:
    owner = _bound(selected)
    before = selected.cursor.snapshot()
    assert isinstance(selected.source, EmptySource)
    owner.require_native_selection(selected)
    assert selected.cursor.snapshot() == before
    assert selected.source.pulls == 0
    assert owner._accounts == {}


@pytest.mark.parametrize("foreign", ["equal", "clock"])
def test_native_selection_refuses_an_equal_or_foreign_selection(
    selected: NativeAccounts, foreign: str
) -> None:
    owner = _bound(selected)
    other = (
        replace(selected)
        if foreign == "equal"
        else replace(
            selected,
            first_clock=replace(selected.first_clock, mapping_identity="other"),
        )
    )
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owner.require_native_selection(other)
    assert isinstance(selected.source, EmptySource)
    assert selected.source.pulls == 0


def test_selection_refuses_default_or_failed_owner(selected: NativeAccounts) -> None:
    with pytest.raises(StateRefused, match="PROFILE"):
        _accounts().require_native_selection(selected)
    owner = _bound(selected)
    owner._walk_failed = True
    with pytest.raises(StateRefused, match="STATE"):
        owner.require_native_selection(selected)


def test_account_selection_accepts_only_the_actual_profile(
    selected: NativeAccounts,
) -> None:
    ordinary, native = _accounts(), _bound(selected)

    ordinary.require_account_selection(None)
    native.require_account_selection(selected)

    with pytest.raises(StateRefused, match="PROFILE"):
        ordinary.require_account_selection(selected)
    with pytest.raises(StateRefused, match="PROFILE"):
        native.require_account_selection(None)
    with pytest.raises(StateRefused, match="PROVENANCE"):
        native.require_account_selection(replace(selected))
    assert isinstance(selected.source, EmptySource)
    assert selected.source.pulls == 0


def test_account_selection_refuses_a_failed_owner() -> None:
    owner = _accounts()
    owner._walk_failed = True
    with pytest.raises(StateRefused, match="STATE"):
        owner.require_account_selection(None)
