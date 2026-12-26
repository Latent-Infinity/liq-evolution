"""Native account input and cost boundaries using state metadata only."""

from copy import deepcopy
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal, assert_never
from uuid import UUID

import pytest

from liq.core import PortfolioState
from liq.evolution.ecology.account_state import _EvaluationAccount
from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters import native_account_codec as codec
from liq.evolution.ecology.adapters.native_account_projection import (
    AccountPublication,
    projected,
)
from liq.evolution.ecology.checkpoint_state import (
    AccountSnapshot,
    DecisionCursor,
    StateRefused,
)
from liq.evolution.ecology.step import DecisionStep
from liq.evolution.ecology.types import PositionTarget
from tests.ecology.test_checkpoint_state import _accounts
from tests.ecology.test_liq_sim_adapter import (
    HEDGE_PER_SIDE,
    ROUND_TRIP,
    SIDES_PER_ROUND_TRIP,
    adapter,
)
from tests.ecology.test_native_account_metadata import _fresh_native_input


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("run_id", "foreign"),
        ("owner_id", "foreign"),
        ("instrument", "foreign"),
    ],
)
def test_fresh_begin_refuses_unbound_constructor_metadata_before_native_effects(
    field: str,
    value: bool | str,
) -> None:
    # Given: actual untouched Simulator construction, without any priced record.
    bindings, simulator = _fresh_native_input()
    initial = simulator.account_state.cash
    # When: only required constructor identity/version metadata disagrees.
    with pytest.raises(StateRefused, match="PROVENANCE"):
        native.NativeEcologyAccount.begin(
            replace(bindings, **{field: value}), fresh_simulator=simulator
        )
    # Then: no new account is installed or balance reset.
    assert simulator.account_state.cash == initial


def test_native_initial_opening_and_rebind_require_actual_constructor_ports() -> None:
    # Given: a legitimate unpriced opening and explicitly supplied UTC initial clock.
    bindings, simulator = _fresh_native_input()
    assert bindings.first_period_start is not None
    opened = bindings.first_period_start - timedelta(seconds=1)
    opening = replace(
        bindings.opening, step=DecisionStep.restored(DecisionCursor(1.0, opened))
    )
    clock = replace(
        bindings.opening_clock,
        initial_native_index=1,
        opened_as_of=opened,
        opening_decision_index=0,
    )
    bindings = replace(bindings, opening=opening, opening_clock=clock)
    account = native.NativeEcologyAccount.begin(bindings, fresh_simulator=simulator)
    saved = account.snapshot()
    assert saved.states[-1].as_of == opened
    # When: restore lacks native bindings or presents a different actual shared clock.
    for supplied in (
        None,
        replace(bindings, opening=replace(opening, step=DecisionStep())),
    ):
        with pytest.raises(StateRefused, match="PROVENANCE"):
            native.NativeEcologyAccount.restored(
                saved,
                agent=opening.agent,
                sizer=opening.sizer,
                simulator=bindings.cost_presentation,
                step=opening.step,
                native_bindings=supplied,
            )
    # Then: constructor/restore metadata cannot silently substitute actual runtime ports.
    assert account.snapshot() == saved


@pytest.mark.parametrize("version", [0, 1, 3])
def test_local_native_envelope_refuses_unknown_schema_without_reinterpreting_payload(
    version: int,
) -> None:
    # Given: an actual unpriced constructor snapshot and its untouched native bytes.
    bindings, simulator = _fresh_native_input()
    saved = native.NativeEcologyAccount.begin(
        bindings, fresh_simulator=simulator
    ).snapshot()
    assert saved.native_fragment is not None
    original = codec._Wire.model_validate_json(saved.native_fragment)
    changed = codec._Wire(
        version=version,
        native_payload=original.native_payload,
        metadata=original.metadata,
    )
    # When: only the local envelope version is unsupported.
    with pytest.raises(StateRefused, match="PROFILE"):
        native.decode_native_state(changed.model_dump_json().encode())
    # Then: no lower-version decoder or fresh constructor replaces the payload.


@pytest.mark.parametrize(
    "field,value",
    [
        ("run_id", "foreign-run"),
        ("poisoned", True),
        ("next_native_fill_offset", 1),
        ("next_native_rejection_offset", 1),
        ("next_native_retired_offset", 1),
        ("next_parent_counter", 1),
        ("live_parent_id", UUID(int=1)),
        ("next_ecology_outcome_offset", 1),
        ("next_ecology_state_offset", 1),
    ],
)
def test_unpriced_restore_refuses_foreign_frontier_and_history_metadata(
    field: str, value: str | bool | int | UUID
) -> None:
    # Given: actual unpriced native bytes with no orders, fills or market records.
    bindings, simulator = _fresh_native_input()
    account = native.NativeEcologyAccount.begin(bindings, fresh_simulator=simulator)
    saved = account.snapshot()
    assert saved.native_fragment is not None
    wire = codec._Wire.model_validate_json(saved.native_fragment)
    corrupt = codec._Wire(
        version=wire.version,
        native_payload=wire.native_payload,
        metadata=replace(wire.metadata, **{field: value}),
    )
    damaged = replace(saved, native_fragment=corrupt.model_dump_json().encode())
    # When: metadata contradicts the actual empty native/outer histories.
    with pytest.raises(StateRefused):
        native.NativeEcologyAccount.restored(
            damaged,
            agent=bindings.opening.agent,
            sizer=bindings.opening.sizer,
            simulator=bindings.cost_presentation,
            step=bindings.opening.step,
            native_bindings=bindings,
        )
    # Then: the valid actual account remains unchanged and acknowledgeable.
    assert account.snapshot() == saved


@pytest.mark.parametrize(
    "operation,reason",
    [("queue", "PROVENANCE"), ("owner", "OWNER"), ("close", "PROVENANCE")],
)
def test_unpriced_native_commands_refuse_missing_or_foreign_origin_metadata(
    operation: Literal["queue", "owner", "close"],
    reason: str,
) -> None:
    # Given: an untouched unpriced account, never an executed financial stream.
    bindings, simulator = _fresh_native_input()
    account = native.NativeEcologyAccount.begin(bindings, fresh_simulator=simulator)
    before, stamp = account.snapshot(), bindings.first_period_start
    assert stamp is not None
    origin = native.LearnedOrigin(0, stamp, 1, 0, "foreign-owner", 0)
    target = PositionTarget("foreign-owner", bindings.instrument, 0.0, stamp)
    # When: a local command lacks or contradicts its required origin identity.
    with pytest.raises(StateRefused, match=reason):
        match operation:
            case "queue":
                account.queue_target(None)
            case "owner":
                account.queue_target(target, origin=origin)
            case "close":
                account.close(stamp)
            case unreachable:
                assert_never(unreachable)
    # Then: no command changes the actual constructor state.
    assert account.snapshot() == before


@pytest.mark.parametrize("invalid", [Decimal(0), Decimal("1e1000")])
def test_scalar_projection_refuses_nonpositive_or_unrepresentable_metadata(
    invalid: Decimal,
) -> None:
    # Given: malformed scalar-only account metadata, without prices, orders or fills.
    portfolio = PortfolioState(
        cash=invalid, positions={}, timestamp=datetime(2026, 1, 1, tzinfo=UTC)
    )
    publication = AccountPublication("metadata", "metadata", portfolio.timestamp)
    # When: the declared float observation cannot represent that metadata.
    with pytest.raises(StateRefused, match="STATE"):
        projected(portfolio, publication, Decimal(0))
    # Then: no observation is manufactured for an invalid monetary scalar.


def test_resolved_cost_provider_reports_the_configured_named_scenario() -> None:
    # Given: the existing declared metadata scenario, including its hedge leg.
    configured = adapter()
    before = configured.cost_provenance()

    # When: resolved construction metadata is requested without executing anything.
    read = getattr(configured, "resolved_provider_config", None)
    assert callable(read), (
        "native construction requires resolved named-cost provider metadata"
    )
    provider = read()

    # Then: actual effective fees and presentation agree with the supplied scenario.
    assert provider.name == configured.venue
    assert (
        provider.fee_params["maker_bps"]
        == ROUND_TRIP / SIDES_PER_ROUND_TRIP + HEDGE_PER_SIDE
    )
    assert provider.fee_params["taker_bps"] == provider.fee_params["maker_bps"]
    assert configured.cost_provenance() == before


def test_resolved_cost_provider_is_deeply_detached_from_the_execution_adapter() -> None:
    # Given: a provider configuration that the caller can mutate after receiving it.
    configured = adapter()
    read = getattr(configured, "resolved_provider_config", None)
    assert callable(read), "resolved provider metadata must be independently owned"
    expected = deepcopy(configured._provider)
    supplied = read()

    # When: both a nested parameter dictionary and the asset list are changed.
    supplied.fee_params.clear()
    supplied.slippage_params.clear()
    supplied.asset_classes.clear()

    # Then: neither actual execution configuration nor a future metadata view changes.
    assert configured._provider == expected
    assert read() == expected


def test_account_snapshot_carries_explicit_profile_and_opaque_native_state() -> None:
    # Given: the same domain snapshot must carry either explicitly selected profile.
    names = {field.name for field in fields(AccountSnapshot)}

    # When: the snapshot representation is inspected without native decoding.
    required = {"accounting_profile", "profile_schema_version", "native_fragment"}

    # Then: new fields preserve legacy normalized defaults and contain no provider type.
    assert required <= names, (
        "account snapshots cannot identify or retain the actual native ledger"
    )
    saved = _accounts().snapshot().members[0]
    assert saved.accounting_profile == "normalized_c03"
    assert saved.profile_schema_version == 1
    assert saved.native_fragment is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("accounting_profile", "native_fifo_ecology_venue"),
        ("profile_schema_version", 2),
        ("profile_schema_version", True),
        ("native_fragment", b"opaque-native-ledger"),
    ],
)
def test_normalized_restore_refuses_foreign_profile_schema_or_native_fragment(
    field: str,
    value: str | int | bytes,
) -> None:
    # Given: a valid default owner and one changed profile discriminator.
    accounts = _accounts()
    saved = accounts.snapshot().members[0]
    member = accounts.member(saved.agent_id)
    rebound = _EvaluationAccount.restored(
        saved,
        agent=member,
        sizer=accounts.sizer,
        simulator=accounts.simulator,
    )
    assert rebound.snapshot() == saved
    malformed = replace(saved, **{field: value})

    # When: a default owner is asked to install that foreign execution profile.
    with pytest.raises(StateRefused, match="PROFILE"):
        _EvaluationAccount.restored(
            malformed,
            agent=member,
            sizer=accounts.sizer,
            simulator=accounts.simulator,
        )

    # Then: no native fragment was discarded and the original owner stayed untouched.
    assert accounts.snapshot().members[0] == saved
