"""Native selection admission without a market source or an executed order."""

import inspect
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal, assert_never

import pytest

from liq.core import Fill as NativeFill
from liq.evolution.ecology.account_factory import (
    AccountClock,
    AccountOpening,
    NativeAccounts,
)
from liq.evolution.ecology.account_origin import ActingPoint
from liq.evolution.ecology.accounts import _OneMember
from liq.evolution.ecology.adapters.native_account import NativeEcologyAccount
from liq.evolution.ecology.adapters.native_account_factory import NativeAccountFactory
from liq.evolution.ecology.agent import PopulationState
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.config import EcologyConfig
from liq.evolution.ecology.driver import WalkCursor
from liq.evolution.ecology.population_accounts import PopulationAccounts
from liq.evolution.ecology.types import BarWindow
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_native_account_metadata import _fresh_native_input


@dataclass(slots=True)
class EmptySource:
    """Count attempted pulls from an empty metadata-only source."""

    pulls: int = 0

    def windows(self) -> Iterator[BarWindow]:
        self.pulls += 1
        return iter(())


def _unexpected_point(window: BarWindow, index: int) -> ActingPoint:
    del window, index
    raise AssertionError("an empty metadata source requested a native financial point")


def test_native_fill_schema_classifies_execution_fields_and_derived_realization() -> (
    None
):
    # Given/When: inspect the actual SDK record vocabulary, without constructing a fill.
    # Then: a new field requires deliberate execution-versus-realization classification.
    assert set(NativeFill.model_fields) == {
        "fill_id",
        "client_order_id",
        "symbol",
        "side",
        "quantity",
        "price",
        "commission",
        "slippage",
        "exchange_order_id",
        "provider",
        "is_partial",
        "timestamp",
        "realized_pnl",
    }


@pytest.fixture
def selected() -> NativeAccounts:
    binding, supplied = _fresh_native_input()
    state = _accounts().population
    assert isinstance(state, PopulationState)
    return NativeAccounts(
        state,
        NativeAccountFactory(
            binding.cost_presentation,
            binding.context,
            supplied.config,
            binding.fx_rates,
        ),
        binding.opening_clock,
        EmptySource(),
        WalkCursor.start(EcologyConfig(run_id=binding.run_id)),
        _unexpected_point,
    )


@pytest.mark.parametrize("damage", ["different_state", "legacy_same_reference", "host"])
def test_native_selection_refuses_incoherent_owner_or_host_before_factory_create(
    selected: NativeAccounts,
    damage: Literal["different_state", "legacy_same_reference", "host"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: actual unpriced model/state objects and a fresh-construction trap.
    assert "native" in inspect.signature(PopulationAccounts).parameters, (
        "population accounts do not yet admit the explicit native selection"
    )
    ordinary = _accounts()
    population: PopulationState | _OneMember = selected.population
    presentation = selected.factory.presentation
    match damage:
        case "different_state":
            assert isinstance(ordinary.population, PopulationState)
            population = ordinary.population
        case "legacy_same_reference":
            legacy = _OneMember(ordinary.member(ordinary.population.agent_ids()[0]))
            population = legacy
            selected = replace(selected, population=legacy)
        case "host":
            presentation = ordinary.simulator
        case unreachable:
            assert_never(unreachable)
    calls: list[str] = []

    def create(
        self: NativeAccountFactory, opening: AccountOpening, *, clock: AccountClock
    ) -> NativeEcologyAccount:
        del self, clock
        calls.append(opening.agent.agent_id)
        raise AssertionError("incoherent selection reached fresh native construction")

    monkeypatch.setattr(NativeAccountFactory, "create", create)
    # When: a selection contradicts its actual state capability or cost presentation.
    with pytest.raises(StateRefused):
        PopulationAccounts(
            population,
            instrument="state-only",
            sizer=ordinary.sizer,
            simulator=presentation,
            opening_equity=ordinary.opening_equity,
            native=selected,
        )
    # Then: no founder construction or source/driver movement happened.
    assert calls == []
    assert selected.cursor.next_index == 0
    assert isinstance(selected.source, EmptySource)
    assert selected.source.pulls == 0


@pytest.mark.parametrize("damage", ["source", "cursor", "point_for"])
def test_native_run_refuses_foreign_runtime_references_before_source_iteration(
    selected: NativeAccounts,
    damage: Literal["source", "cursor", "point_for"],
) -> None:
    # Given: real fresh unpriced accounts and their one selected empty source/cursor.
    assert "native" in inspect.signature(PopulationAccounts).parameters, (
        "population accounts do not yet admit the explicit native selection"
    )
    ordinary, config = _accounts(), EcologyConfig(run_id=selected.cursor.run_id)
    owner = PopulationAccounts(
        selected.population,
        instrument="state-only",
        sizer=ordinary.sizer,
        simulator=selected.factory.presentation,
        opening_equity=ordinary.opening_equity,
        native=selected,
    )
    before = owner.snapshot()
    source, cursor, point_for = selected.source, selected.cursor, selected.point_for
    foreign = EmptySource()
    match damage:
        case "source":
            source = foreign
        case "cursor":
            cursor = WalkCursor.start(config)
        case "point_for":

            def foreign_point(window: BarWindow, index: int) -> ActingPoint:
                return _unexpected_point(window, index)

            point_for = foreign_point
        case unreachable:
            assert_never(unreachable)
    # When: only one selected runtime reference is replaced.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owner.run(source, config, cursor=cursor, point_for=point_for)
    # Then: unchanged owners and zero iteration distinguish early binding admission.
    assert owner.snapshot() == before
    assert selected.cursor.next_index == 0
    assert isinstance(selected.source, EmptySource)
    assert selected.source.pulls == foreign.pulls == 0
