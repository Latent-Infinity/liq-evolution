"""Pure native selection vocabulary and shared default sizing/rate contracts."""

from dataclasses import MISSING, fields
from inspect import signature
from typing import get_type_hints

from liq.evolution.ecology import account_factory as factory
from liq.evolution.ecology import account_origin as origins
from liq.evolution.ecology.account_state import _EvaluationAccount
from liq.evolution.ecology.adapters import native_account_bindings as bindings
from liq.evolution.ecology.ports import ExecutionSimulator
from liq.evolution.ecology.types import PositionTarget
from tests.ecology.test_native_account_metadata import _fresh_native_input


def test_native_selection_declares_required_same_owner_source_cursor_references() -> (
    None
):
    # Given: runtime association declarations, no market/bar/account activation.
    assert hasattr(factory, "NativeAccounts"), (
        "native selection needs explicit population/source/cursor references"
    )
    # When: required runtime field vocabulary is inspected without creating a fake producer.
    declared = fields(factory.NativeAccounts)
    # Then: one immutable record carries actual references, with no synthesized defaults.
    assert tuple(field.name for field in declared) == (
        "population",
        "factory",
        "first_clock",
        "source",
        "cursor",
        "point_for",
    )
    assert all(
        field.default is MISSING and field.default_factory is MISSING
        for field in declared
    )
    assert factory.NativeAccounts.__dataclass_params__.frozen
    assert tuple(factory.NativeAccounts.__slots__) == tuple(
        field.name for field in declared
    )


def test_native_factory_declares_same_named_cost_presentation_without_an_extra_operation() -> (
    None
):
    # Given: only the existing pure five-operation Protocol.
    assert hasattr(factory.AccountFactory, "presentation"), (
        "native host and factory need one actual named-cost presentation"
    )
    declared = vars(factory.AccountFactory)["presentation"]
    # When: the readonly declaration is inspected, never invoked as a Protocol stub.
    assert isinstance(declared, property) and declared.fget is not None
    # Then: it exposes the existing port and preserves the five actual operations.
    assert declared.fset is None
    assert get_type_hints(declared.fget)["return"] is ExecutionSimulator
    assert {
        name
        for name, value in vars(factory.AccountFactory).items()
        if not name.startswith("_") and callable(value)
    } == {"create", "restore", "advance", "queue", "depart"}


def test_old_adapter_rate_identity_is_the_same_pure_function_and_retains_actual_empty_map() -> (
    None
):
    # Given: actual existing unpriced runtime rates are explicitly empty, not fabricated FX data.
    supplied, _ = _fresh_native_input()
    assert supplied.fx_rates == {}
    assert hasattr(origins, "rates_identity"), (
        "source and provider must share one pure exact rate identity"
    )
    # When: both public import paths receive the same actual admitted map.
    assert bindings.rates_identity is origins.rates_identity
    # Then: the preexisting canonical empty-map SHA remains unchanged.
    assert (
        origins.rates_identity(supplied.fx_rates)
        == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    )


def test_shared_sizing_returns_the_existing_target_while_default_wrapper_signature_stays() -> (
    None
):
    # Given: a reusable sizing contract, without inventing a bar or a positive return.
    assert hasattr(_EvaluationAccount, "_size_target"), (
        "native queueing must reuse actual sizing/log/rejection logic"
    )
    # When: signatures/types are inspected without executing a fake financial producer.
    helper = _EvaluationAccount._size_target
    wrapped = _EvaluationAccount._form_the_target_the_next_bar_acts_on
    # Then: the helper returns the original optional target and the old entry point is intact.
    assert tuple(signature(helper).parameters) == ("self", "window", "published")
    assert tuple(signature(wrapped).parameters) == ("self", "window", "published")
    assert get_type_hints(helper)["return"] == PositionTarget | None
    assert get_type_hints(wrapped)["return"] is type(None)
