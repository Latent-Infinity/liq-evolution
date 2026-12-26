"""Native origin and exact scalar contracts exercised without financial source data."""

import hashlib
import importlib
import importlib.metadata
import importlib.util
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import ModuleType
from typing import Literal

import pytest
from pydantic import TypeAdapter, ValidationError

from liq.evolution.ecology.account_factory import AccountClock
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters import native_account_bindings as binding_api
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.step import DecisionStep
from liq.evolution.ecology.types import PositionTarget
from liq.sim.config import SimulatorConfig
from liq.sim.continuation import ContinuationContext, ExecutionProfile
from liq.sim.simulator import Simulator
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_liq_sim_adapter import adapter


def _state_api() -> ModuleType:
    name = "liq.evolution.ecology.adapters.native_account_state"
    assert importlib.util.find_spec(name) is not None, (
        "native provenance requires typed local state"
    )
    return importlib.import_module(name)


def test_native_origin_metadata_has_a_detached_typed_representation() -> None:
    # Given: pure origin metadata, with no market record or order.
    api = _state_api()
    as_of = datetime(2026, 1, 1, tzinfo=UTC)

    # When: a valid already-normalized decision origin is captured.
    origin = api.LearnedOrigin(
        agent_id="metadata-owner",
        learned_revision=3,
        decision_index=7,
        as_of=as_of,
        matures_at_index=8,
        native_origin_index=11,
    )

    # Then: actual maturity/native mapping remains explicit and immutable.
    assert origin.matures_at_index == origin.decision_index + 1
    assert origin.native_origin_index == 11
    assert origin.learned_revision == 3
    assert origin.as_of == as_of


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("agent_id", ""),
        ("learned_revision", -1),
        ("learned_revision", True),
        ("decision_index", -1),
        ("decision_index", True),
        ("matures_at_index", 7),
        ("native_origin_index", -1),
        ("decision_index", 2**63),
        ("as_of", datetime(2026, 1, 1)),
    ],
)
def test_native_origin_refuses_noncanonical_identity_revision_maturity_and_clock(
    field: str,
    value: str | int | datetime,
) -> None:
    # Given: a valid control and one malformed origin metadata field.
    api = _state_api()
    origin = api.LearnedOrigin(
        agent_id="metadata-owner",
        learned_revision=3,
        decision_index=7,
        as_of=datetime(2026, 1, 1, tzinfo=UTC),
        matures_at_index=8,
        native_origin_index=11,
    )

    # When: the malformed origin crosses the typed state boundary.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        replace(origin, **{field: value})

    # Then: the genuine supplied control was not mutated.
    assert origin.agent_id == "metadata-owner"
    assert origin.learned_revision == 3


@pytest.mark.parametrize(
    "pairs",
    [
        (("later", 1), ("earlier", 2)),
        (("owner", 1), ("owner", 2)),
        (("owner", True),),
        (),
        (("owner", -1),),
    ],
)
def test_native_book_origin_refuses_invented_or_noncanonical_member_revisions(
    pairs: tuple[tuple[str, int], ...],
) -> None:
    # Given: an actual aggregate origin has canonical member revisions, no book revision.
    api = _state_api()
    constructor = getattr(api, "BookOrigin", None)
    assert callable(constructor), (
        "native book provenance requires actual member revisions"
    )
    metadata = {
        "book_id": "aggregate-book",
        "decision_index": 7,
        "as_of": datetime(2026, 1, 1, tzinfo=UTC),
        "matures_at_index": 8,
        "native_origin_index": 11,
    }
    control = constructor(member_revisions=(("member", 3),), **metadata)

    # When: absent, duplicate, reordered or invalid member provenance is supplied.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        constructor(member_revisions=pairs, **metadata)

    # Then: the immutable valid aggregate provenance is unchanged.
    assert control.member_revisions == (("member", 3),)


@pytest.mark.parametrize("revision", [-1, True, 2**63])
def test_departure_origin_refuses_a_missing_portable_last_learned_revision(
    revision: int,
) -> None:
    # Given: departure preserves actual last learned state, without another normalization.
    api = _state_api()
    constructor = getattr(api, "DepartureOrigin", None)
    assert callable(constructor), "closing provenance must retain actual departed state"
    metadata = {
        "agent_id": "departed-owner",
        "decision_index": 7,
        "as_of": datetime(2026, 1, 1, tzinfo=UTC),
        "matures_at_index": 8,
        "native_origin_index": 11,
    }
    control = constructor(last_learned_revision=3, **metadata)

    # When: the actual last revision is malformed.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        constructor(last_learned_revision=revision, **metadata)

    # Then: the original last revision is retained instead of incremented at death.
    assert control.last_learned_revision == 3


def test_local_decimal_metadata_preserves_the_exact_string_representation() -> None:
    # Given: a nonfinancial decimal metadata scalar with meaningful trailing zeroes.
    api = _state_api()
    scalar = getattr(api, "ExactDecimal", None)
    assert scalar is not None, "local native Decimal values need an exact wire boundary"
    adapter = TypeAdapter(scalar)
    value = Decimal("1.2300")

    # When: the local scalar is encoded and decoded independently of an account.
    encoded = adapter.dump_json(value)
    restored = adapter.validate_json(encoded)

    # Then: decimal identity never passes through a binary float.
    assert encoded == b'"1.2300"'
    assert restored.as_tuple() == value.as_tuple()


@pytest.mark.parametrize("numeric_json", [b"1.23", b"123"])
def test_local_decimal_wire_refuses_json_numbers_instead_of_coercing_them(
    numeric_json: bytes,
) -> None:
    # Given: JSON numeric metadata is not the declared exact Decimal string wire.
    api = _state_api()
    adapter = TypeAdapter(api.ExactDecimal)

    # When: the numeric token is decoded at the primitive boundary.
    with pytest.raises(ValidationError):
        adapter.validate_json(numeric_json)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("agent_id", "foreign-owner"),
        ("instrument", ""),
        ("as_of", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=1)),
        ("target_exposure", float("nan")),
    ],
)
def test_origin_target_refuses_mismatched_or_unrepresentable_pending_metadata(
    field: str,
    value: str | datetime | float,
) -> None:
    # Given: pending metadata only, never executed as a signal or order.
    api = _state_api()
    as_of = datetime(2026, 1, 1, tzinfo=UTC)
    origin = api.LearnedOrigin(
        agent_id="metadata-owner",
        learned_revision=3,
        decision_index=7,
        as_of=as_of,
        matures_at_index=8,
        native_origin_index=11,
    )
    target = PositionTarget("metadata-owner", "state-only", 0.0, as_of)
    control = api.OriginTarget(target, origin)

    # When: target identity, time or finite representation disagrees with its origin.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        api.OriginTarget(replace(target, **{field: value}), origin)

    # Then: the original unexecuted metadata remains unchanged.
    assert control.target == target


def test_aggregate_origin_maps_only_actual_member_revision_metadata() -> None:
    # Given: aggregate provenance metadata without a market record or executed order.
    api = _state_api()
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    pairs = (("member-a", 3), ("member-b", 7))
    origin = api.BookOrigin(7, stamp, 8, 11, "metadata-book", pairs)

    # When: that aggregate owns an unexecuted metadata target.
    captured = api.OriginTarget(
        PositionTarget("metadata-book", "state-only", 0.0, stamp), origin
    )

    # Then: canonical identity retains member versions, never an invented book version.
    assert api.origin_identity(captured.origin) == ("book", pairs)
    assert captured.origin is origin


@pytest.mark.parametrize("token", [b'"NaN"', b'"Infinity"', b'"-Infinity"'])
def test_exact_decimal_metadata_refuses_nonfinite_string_tokens(token: bytes) -> None:
    # Given: malformed scalar wire metadata without price, quantity or cash observations.
    adapter = TypeAdapter(_state_api().ExactDecimal)
    # When: a nonfinite scalar crosses the exact declared wire boundary.
    with pytest.raises(ValidationError):
        adapter.validate_json(token)
    # Then: no nonfinite executable scalar is admitted.


@pytest.mark.parametrize("phase", ["first-admitted", "first-filled", "complete"])
def test_probe_phase_requires_its_original_actual_parent_graph(
    phase: Literal["first-admitted", "first-filled", "complete"],
) -> None:
    # Given: valid phase metadata cannot substitute for absent native history.
    api = _state_api()
    binding_api.validate_probe_binding(api.ProductionWhole(), (), {})
    # When: a probe claims progress without its actual original parent/child graph.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        binding_api.validate_probe_binding(api.TwoChildProbe(0, phase), (), {})
    # Then: no metadata-only probe becomes an executable account.


def _fresh_native_input() -> tuple[native.NativeAccountBindings, Simulator]:
    """Unpriced construction metadata only; never a source or positive financial fixture."""
    accounts, presentation = _accounts(), adapter()
    provider = presentation.resolved_provider_config()
    provider.borrow_rate_annual = Decimal(0)
    rng = random.getstate()
    try:
        simulator = Simulator(
            provider_config=provider,
            config=SimulatorConfig(
                initial_capital=Decimal(str(accounts.opening_equity)),
                max_position_pct=presentation.maximum_position_exposure,
            ),
        )
    finally:
        random.setstate(rng)
    member = accounts.member(accounts.population.agent_ids()[0])
    identity = hashlib.sha256(b"unpriced-construction-metadata").hexdigest()
    context = ContinuationContext.for_simulator(
        simulator,
        run_id="metadata-run",
        owner_id=member.agent_id,
        config_hash=identity,
        source_hash=identity,
        cost_scenario_id=presentation.cost_scenario_id,
        dependency_versions=(("liq-sim", importlib.metadata.version("liq-sim")),),
        input_bindings=(("ecology_native_mapping", identity),),
        execution_profile=ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE,
        instrument=accounts.instrument,
        maximum_position_exposure=Decimal(str(presentation.maximum_position_exposure)),
    )
    opening = native.AccountOpening(
        member,
        accounts.instrument,
        accounts.sizer,
        DecisionStep(),
        accounts.opening_equity,
    )
    bindings = native.NativeAccountBindings(
        1,
        "native_fifo_ecology_venue",
        "metadata-run",
        member.agent_id,
        accounts.instrument,
        context,
        opening,
        presentation,
        AccountClock(0, datetime(2026, 1, 1, tzinfo=UTC), None, None, identity, False),
        {},
    )
    return bindings, simulator
