"""Opaque identity controls for the connected decoded-state consumer."""

import ast
import hashlib
import inspect
from pathlib import Path
from textwrap import dedent
from types import MappingProxyType, SimpleNamespace

import pytest

from liq.evolution.ecology import account_factory as contracts
from liq.evolution.ecology import population_accounts as population
from liq.evolution.ecology.adapters import native_account_factory as adapter
from liq.evolution.ecology.adapters.native_account_state import (
    NativeEcologyAccountState,
)
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID


class Cancelled(BaseException):
    pass


class Legacy:
    presentation = object()

    def create(self, opening, *, clock):
        raise AssertionError("UNRELEASED_CREATE")

    def restore(self, saved, *, opening, clock):
        raise AssertionError("UNINSTRUMENTED_LEGACY")

    def advance(self, account, point, *, closing):
        raise AssertionError("UNRELEASED_ADVANCE")

    def queue(self, account, target, *, origin):
        raise AssertionError("UNRELEASED_QUEUE")

    def depart(self, account, *, origin):
        raise AssertionError("UNRELEASED_DEPART")


def snapshot(identity):
    return SimpleNamespace(
        agent_id=identity,
        instrument="opaque-instrument",
        native_fragment=object(),
        accounting_profile="native_fifo_ecology_venue",
    )


def setup(monkeypatch):
    members = tuple(snapshot(key) for key in ("active", "closed", "closing"))
    book = snapshot(BOOK_ACCOUNT_ID)
    saved = SimpleNamespace(members=members, book=book, instrument="opaque-instrument")
    held = {
        x.agent_id: object.__new__(NativeEcologyAccountState) for x in (*members, book)
    }
    clocks = {key: object() for key in held}
    events, failures, returned, openings = [], {}, [], {}
    selected = object.__new__(adapter.NativeAccountFactory)
    owner = object.__new__(population.PopulationAccounts)
    for name in ("sizer", "simulator", "step", "log"):
        object.__setattr__(owner, name, object())

    def effect(name, *values):
        events.append((name, *values))
        if name in failures:
            raise failures[name]

    def opening(self, identity):
        assert self is owner
        effect("opening", identity)
        value = SimpleNamespace(
            agent=object(), sizer=self.sizer, step=self.step, log=self.log
        )
        openings[identity] = value
        return value

    def preflight(self, supplied_opening, clock):
        assert self is selected
        effect("preflight", supplied_opening, clock)
        return bindings

    def suffix(self, supplied_saved, supplied_held, *, opening, bindings):
        assert self is selected
        effect("suffix", supplied_saved, supplied_held, opening, bindings)
        value = object()
        returned.append(value)
        return value

    def decode(fragment):
        effect("decode", fragment)
        return decoded

    def legacy_restore(self, supplied_saved, *, opening, clock):
        effect("legacy", self, supplied_saved, opening, clock)
        return object()

    def normalized(supplied_saved, **ports):
        effect("normalized", supplied_saved, ports)
        return object()

    bindings, decoded = object(), object.__new__(NativeEcologyAccountState)
    monkeypatch.setattr(population.PopulationAccounts, "_opening", opening)
    monkeypatch.setattr(adapter.NativeAccountFactory, "_preflight", preflight)
    monkeypatch.setattr(adapter.NativeAccountFactory, "_restore_decoded", suffix)
    monkeypatch.setattr(adapter, "decode_native_state", decode)
    monkeypatch.setattr(Legacy, "restore", legacy_restore)
    monkeypatch.setattr(
        population._EvaluationAccount, "restored", staticmethod(normalized)
    )
    native = SimpleNamespace(factory=selected)

    def require_slots(**changes):
        values = {
            "saved": saved,
            "native": native,
            "opening_clocks": clocks,
            "decoded_states": held,
        }
        values.update(changes)
        operation = getattr(
            population.PopulationAccounts, "_require_decoded_slots", None
        )
        assert callable(operation), "actual restored must preflight decoded slots"
        return operation(**values)

    def rebind(member, **changes):
        values = {"native": native, "opening_clocks": clocks, "decoded_states": held}
        values.update(changes)
        operation = getattr(owner, "_rebind", None)
        assert callable(operation), "member and BOOK need the same actual rebind"
        return operation(member, **values)

    return SimpleNamespace(
        saved=saved,
        members=members,
        book=book,
        held=held,
        clocks=clocks,
        events=events,
        failures=failures,
        returned=returned,
        selected=selected,
        owner=owner,
        native=native,
        bindings=bindings,
        decoded=decoded,
        openings=openings,
        slots=require_slots,
        rebind=rebind,
    )


@pytest.fixture
def held(monkeypatch):
    return setup(monkeypatch)


def function_node(operation):
    return ast.parse(dedent(inspect.getsource(operation))).body[0]


def ast_hash(value):
    return hashlib.sha256(
        ast.dump(value, include_attributes=False).encode()
    ).hexdigest()


def immutable_map(held):
    return MappingProxyType(held.held)


ORIGINAL_AST_HASHES = {
    "AccountFactory": "16fb866db2e2dedd65340482e7a5f53cc88c36205b55d9609891d5672db078fb",
    "NativeAccounts": "7e4869ff319e92a16d16b03d87657186495fb5c2c52cfbf88d58124d3322c13a",
    "restore": "eab592b29eb3a9685aa10c5d1422b657753bea021d9e59603b8a4dd36086a119",
}


def optional_capability_preserves_original_five_operation_protocol():
    capability = getattr(contracts, "DecodedAccountFactory", None)
    assert capability is not None, "missing optional decoded-state capability"
    assert not isinstance(Legacy(), capability)
    assert isinstance(object.__new__(adapter.NativeAccountFactory), capability)
    assert (
        ast_hash(function_node(contracts.AccountFactory))
        == ORIGINAL_AST_HASHES["AccountFactory"]
    )
    assert (
        ast_hash(function_node(contracts.NativeAccounts))
        == ORIGINAL_AST_HASHES["NativeAccounts"]
    )
    assert (
        ast_hash(function_node(adapter.NativeAccountFactory.restore))
        == ORIGINAL_AST_HASHES["restore"]
    )
    assert set(inspect.signature(capability.restore_decoded).parameters) == {
        "self",
        "saved",
        "held",
        "opening",
        "clock",
    }


def restored_actual_call_graph_preflights_before_allocation_and_shares_member_book_helper():
    restored = function_node(population.PopulationAccounts.restored)
    calls = [node for node in ast.walk(restored) if isinstance(node, ast.Call)]
    preflight = [
        node
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and node.func.attr == "_require_decoded_slots"
    ]
    assert len(preflight) == 1, "connected map preflight missing"
    allocation = next(
        node
        for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr == "__new__"
    )
    assert preflight[0].lineno < allocation.lineno
    rebind = [
        node
        for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr == "_rebind"
    ]
    assert len(rebind) == 2
    assert ast.unparse(rebind[0].args[0]) == "held"
    assert ast.unparse(rebind[1].args[0]) == "saved.book"
    assert all(
        [ast.unparse(value) for value in call.args[1:]]
        == ["native", "opening_clocks", "decoded_states"]
        for call in rebind
    )
    assert not any(
        isinstance(node, ast.FunctionDef) and node.name == "rebind"
        for node in ast.walk(restored)
    )


def require_reviewed_factory_source_identity():
    from liq.evolution.ecology.adapters import native_account_capture as capture
    from liq.evolution.ecology.adapters import native_account_capture_measure as measure

    pin = capture.EXPECTED_SERIALIZER_SOURCE_SHA256[23]
    assert pin == "d0a2b6f06adcd0db4d357741a4ef28b1211585ffaff5daa9d1b4f2868c90ddab"
    function = ast.parse(inspect.getsource(measure.serializer_source_files)).body[0]
    assert isinstance(function, ast.FunctionDef)
    returned = next(node for node in function.body if isinstance(node, ast.Return))
    assert isinstance(returned.value, ast.Tuple)
    assert ast.unparse(returned.value.elts[23]) == "factory.__file__"
    selected = measure.serializer_source_files()
    assert len(selected) == len(capture.EXPECTED_SERIALIZER_SOURCE_SHA256) == 29
    assert Path(selected[23]) == Path(contracts.__file__)
    assert hashlib.sha256(Path(selected[23]).read_bytes()).hexdigest() == pin
