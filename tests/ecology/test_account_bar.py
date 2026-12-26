"""Provider-free current-bar vocabulary without constructing financial observations."""

from dataclasses import MISSING, fields
from decimal import Decimal
from inspect import Parameter, signature
from pathlib import Path
from typing import Protocol, get_type_hints

import pytest

from liq.evolution.ecology import account_factory as factory
from liq.evolution.ecology.account_origin import BookOrigin
from liq.evolution.ecology.types import AccountState
from tests.support import boundary_scan


def _required() -> None:
    for name in (
        "BookExecutionFill",
        "NativeBookExecution",
        "AccountBar",
        "AccountFactory",
    ):
        assert hasattr(factory, name), (
            f"native-only factory requires the declared {name} contract"
        )


@pytest.mark.parametrize(
    "name,names",
    [
        (
            "BookExecutionFill",
            (
                "parent_order_id",
                "child_order_id",
                "fill_id",
                "parent_origin",
                "signed_quantity",
                "account_currency_price",
                "commission",
            ),
        ),
        (
            "NativeBookExecution",
            (
                "owner_id",
                "instrument",
                "decision_index",
                "native_bar_index",
                "period_start",
                "period_end",
                "source_content_hash",
                "mapping_identity",
                "fx_identity",
                "previous_native_index",
                "previous_period_end",
                "previous_unit_close",
                "unit_open",
                "unit_close",
                "prior_quantity",
                "post_quantity",
                "opening_equity",
                "closing_equity",
                "commissions_before",
                "commissions_after",
                "fills",
            ),
        ),
        ("AccountBar", ("observation", "lifecycle_complete", "native_execution")),
    ],
)
def test_current_bar_records_have_required_frozen_slots_without_value_repr(
    name: str,
    names: tuple[str, ...],
) -> None:
    # Given: declarations only, not invented quantities, prices, fills or book rows.
    _required()
    declared = getattr(factory, name)
    # When: the actual public record's portable fields and dataclass settings are read.
    members = fields(declared)
    # Then: every field is explicit and the interface cannot accidentally print values.
    assert tuple(field.name for field in members) == names
    assert all(
        field.default is MISSING and field.default_factory is MISSING
        for field in members
    )
    assert declared.__dataclass_params__.frozen
    assert declared.__dataclass_params__.repr is False
    assert tuple(declared.__slots__) == names
    assert declared.__repr__ is object.__repr__


def test_current_bar_type_vocabulary_retains_actual_units_and_book_origins() -> None:
    # Given: the exact pure declarations, without instantiating a financial record.
    _required()
    fill = get_type_hints(factory.BookExecutionFill)
    evidence = get_type_hints(factory.NativeBookExecution)
    bar = get_type_hints(factory.AccountBar)
    # When/Then: quantities/prices/costs stay Decimal and book origins stay genuine typed inputs.
    assert fill["parent_origin"] is BookOrigin
    assert all(
        fill[name] is Decimal
        for name in ("signed_quantity", "account_currency_price", "commission")
    )
    assert evidence["previous_unit_close"] == Decimal | None
    assert evidence["fills"] == tuple[factory.BookExecutionFill, ...]
    assert bar["observation"] is AccountState
    assert bar["native_execution"] == factory.NativeBookExecution | None


def test_native_factory_has_only_five_explicit_operations_and_no_runtime_owner_import() -> (
    None
):
    # Given: a native-only Protocol, not a default delegate or executable stub.
    _required()
    contract = factory.AccountFactory
    # When: the actual declared operations/signatures and runtime namespace are inspected.
    operations = {
        name
        for name, value in vars(contract).items()
        if not name.startswith("_") and callable(value)
    }
    # Then: explicit creation/restoration/advance/queue/departure never require a provider import.
    assert Protocol in contract.__bases__
    assert operations == {"create", "restore", "advance", "queue", "depart"}
    assert signature(contract.create).parameters["clock"].kind is Parameter.KEYWORD_ONLY
    assert signature(contract.queue).parameters["origin"].default is Parameter.empty
    assert "_EvaluationAccount" not in vars(factory)
    assert "AccountSnapshot" not in vars(factory)
    assert "IntentFormer" not in vars(factory)


def test_actual_factory_module_cannot_reach_a_native_provider() -> None:
    # Given: the real source module; no neutral fake source replaces it.
    _required()
    root = Path(factory.__file__).resolve().parent
    src = root.parents[2]
    # When: the existing transitive boundary scanner follows its actual imports.
    violations = boundary_scan.ecology_transitive_reach(ecology_root=root, src_root=src)
    # Then: the pure factory declarations cannot bring native execution into core.
    assert not [
        v
        for v in violations
        if v.startswith("liq.evolution.ecology.account_factory reaches ")
    ]
