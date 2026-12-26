"""Check trusted declared field shapes before counting their serialization routes."""

from __future__ import annotations

import math
import types
import typing
from collections.abc import Mapping
from pathlib import Path, PosixPath, WindowsPath
from types import MappingProxyType
from typing import Final

from liq.evolution.ecology.checkpoint_state import StateRefused


def check_hint[H, V](hint: H, value: V, *, rng: bool = False) -> None:
    """Inspect only an admitted record's existing program annotation, never a payload type tag."""
    if isinstance(hint, typing.TypeAliasType):
        check_hint(hint.__value__, value, rng=rng)
        return
    if hint is typing.Any:
        _any(value, rng=rng)
        return
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Annotated:
        check_hint(args[0], value, rng=rng)
        return
    if origin in (typing.Union, types.UnionType):
        for option in args:
            try:
                check_hint(option, value, rng=rng)
            except StateRefused:
                continue
            return
        raise StateRefused("STATE")
    if origin is typing.Literal:
        if not any(type(value) is type(option) and value == option for option in args):
            raise StateRefused("STATE")
        return
    if origin in (dict, Mapping):
        if type(value) not in (dict, MappingProxyType):
            raise StateRefused("STATE")
        if not isinstance(value, Mapping):
            raise StateRefused("STATE")
        for key, child in value.items():
            check_hint(args[0], key, rng=rng)
            check_hint(args[1], child, rng=rng)
        return
    if origin in (tuple, list):
        if type(value) is not origin:
            raise StateRefused("STATE")
        if not isinstance(value, tuple | list):
            raise StateRefused("STATE")
        variadic = len(args) == 2 and args[1] is Ellipsis
        if not variadic and origin is tuple and (len(value) != len(args)):
            raise StateRefused("STATE")
        for index, child in enumerate(value):
            check_hint(
                args[0] if variadic or origin is list else args[index], child, rng=rng
            )
        return
    if hint is float:
        if not (type(value) is int or type(value) is float):
            raise StateRefused("STATE")
        if (
            type(value) is int
            and (not -(1 << 63) <= value < 1 << 64)
            or not math.isfinite(value)
        ):
            raise StateRefused("STATE")
        return
    if hint is Path:
        if type(value) not in (PosixPath, WindowsPath):
            raise StateRefused("STATE")
        return
    if type(value) is not hint:
        raise StateRefused("STATE")


def _any[V](value: V, *, rng: bool) -> None:
    """The actual finite-JSON metadata domain, with tuples only for native RNG state."""
    if type(value) in (type(None), bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise StateRefused("STATE")
        return
    if type(value) is dict:
        if not isinstance(value, dict) or any(type(key) is not str for key in value):
            raise StateRefused("STATE")
        for child in value.values():
            _any(child, rng=rng)
        return
    if type(value) is list or (rng and type(value) is tuple):
        if not isinstance(value, list | tuple):
            raise StateRefused("STATE")
        for child in value:
            _any(child, rng=rng)
        return
    raise StateRefused("STATE")


EXPECTED_FIELDS: Final = tuple(
    tuple(names.split())
    for names in (
        # ns.ContinuationCursor
        ("next_bar_index last_bar_timestamp next_bar_timestamp source_exhausted"),
        # ns.ExecutionSlice
        "request executed_quantity",
        # ns.OutstandingOrder
        (
            "order origin_bar_index sliced executed_quantity remaining_quantity "
            "children seen_fill_ids"
        ),
        # ns.RetiredOrder
        "order disposition reason",
        # ns.PendingOrder
        "origin_bar_index order_id",
        # ns.AllocatedIdentity
        "counter purpose identity",
        # ns.InputFillIdentity
        "fill_id parent_order_id child_order_id absolute_bar_index",
        # ns.SimulatorContinuation
        (
            "schema_version context cursor native_checkpoint outstanding pending "
            "active_order_ids became_eligible fills equity_curve portfolio_states "
            "rejected_orders funding_charged slippage_samples identity_counter "
            "halted retired_orders identity_allocations input_fill_identities"
        ),
        # nc.ContinuationContext
        (
            "run_id owner_id config_hash source_hash cost_scenario_id "
            "simulator_fingerprint dependency_versions input_bindings "
            "min_order_delay_bars execution_profile instrument "
            "maximum_position_exposure"
        ),
        # checkpoint.SimulationCheckpoint
        (
            "backtest_id config_hash provider_config simulator_config "
            "account_state current_day peak_equity daily_start_equity "
            "kill_switch_engaged active_brackets random_state trades_today "
            "starting_equity schema_version"
        ),
        # accounting.PositionLot
        "quantity entry_price entry_time",
        # accounting.SettlementEntry
        "amount release_time",
        # accounting.PositionRecord
        "lots realized_pnl",
        # accounting.AccountState
        (
            "cash unsettled_cash positions settlement_queue day_trades_remaining "
            "account_currency last_swap_time"
        ),
        # brackets.BracketState
        "stop_loss take_profit parent_id",
        # simulator.RejectedOrder
        "order reason timestamp",
        # config.CalibrationConfig
        "enabled method",
        # config.EVThresholdConfig
        "enabled min_precision min_recall min_trades target_ev",
        # config.FundingConfig
        "scenario enabled",
        # config.SlippageReportingConfig
        "percentiles",
        # config.RiskCapsConfig
        (
            "net_position_cap_pct pyramiding_layers equity_floor_pct "
            "frequency_cap_per_day"
        ),
        # config.SimulatorConfig
        (
            "initial_capital min_order_delay_bars max_daily_loss_pct "
            "max_drawdown_pct max_position_pct max_gross_leverage "
            "benchmark_symbol checkpoint_interval checkpoint_dir random_seed "
            "log_level log_to_file log_file_path log_format "
            "enable_survivorship_warning survivorship_min_duration_days "
            "fill_policy enable_overfitting_warning overfitting_param_trade_ratio "
            "calibration ev_thresholds funding slippage_reporting risk_caps"
        ),
        # config.ProviderConfig
        (
            "name asset_classes fee_model fee_params slippage_model "
            "slippage_params margin_type initial_margin_rate "
            "maintenance_margin_rate short_enabled borrow_rate_annual "
            "locate_required settlement_days pdt_enabled pdt_min_equity "
            "account_currency"
        ),
        # core.PortfolioState
        (
            "cash unsettled_cash positions realized_pnl buying_power margin_used "
            "day_trades_remaining pending_orders currency timestamp"
        ),
        # core.Position
        (
            "symbol quantity average_price realized_pnl timestamp current_price "
            "asset_class avg_entry_price"
        ),
        # core.OrderRequest
        (
            "client_order_id external_client_order_id symbol side order_type "
            "quantity limit_price stop_price reference_price time_in_force "
            "timestamp policy_id confidence tags metadata"
        ),
        # core.Fill
        (
            "fill_id client_order_id symbol side quantity price commission "
            "slippage realized_pnl exchange_order_id provider is_partial "
            "timestamp"
        ),
        # st.UnmarkedFlat
        "as_of",
        # st.MarkedClose
        (
            "native_index decision_index period_start period_end raw_close "
            "account_unit_mark fx_identity"
        ),
        # st.Closing
        "origin",
        # st.Closed
        "decision_index as_of",
        # st.QueueDisposition
        "old replacement decision_index as_of kind",
        # st.TwoChildProbe
        "parent_counter phase",
        # st.ExecutionLink
        (
            "parent_counter origin_target native_parent_id "
            "original_native_origin_index original_quantity executed_quantity "
            "remaining_quantity child_ids fill_ids native_fill_begin "
            "native_fill_end native_rejection_begin native_rejection_end "
            "ecology_outcome_begin ecology_outcome_end disposition "
            "retirement_reason"
        ),
        # st.NativeAccountMetadata
        (
            "schema_version profile run_id owner_id instrument opening_clock "
            "valuation observation queued_target links live_parent_id "
            "next_parent_counter next_native_fill_offset "
            "next_native_rejection_offset next_native_retired_offset "
            "next_ecology_outcome_offset next_ecology_state_offset "
            "queue_dispositions lifecycle admission_state poisoned"
        ),
        # origin.LearnedOrigin
        (
            "decision_index as_of matures_at_index native_origin_index agent_id "
            "learned_revision"
        ),
        # origin.BookOrigin
        (
            "decision_index as_of matures_at_index native_origin_index book_id "
            "member_revisions"
        ),
        # origin.DepartureOrigin
        (
            "decision_index as_of matures_at_index native_origin_index agent_id "
            "last_learned_revision"
        ),
        # origin.OriginTarget
        "target origin",
        # factory.AccountClock
        (
            "initial_native_index first_period_start opened_as_of "
            "opening_decision_index mapping_identity opening_at_source_eof"
        ),
        # ecology.PositionTarget
        "agent_id instrument target_exposure as_of",
        # ecology.AccountState
        "agent_id as_of equity exposures costs_charged",
        # st.Active
        "",
        # st.ProductionWhole
        "",
        # st.NativeEcologyAccountState
        (
            "schema_version profile run_id owner_id instrument opening_clock "
            "valuation observation queued_target links live_parent_id "
            "next_parent_counter next_native_fill_offset "
            "next_native_rejection_offset next_native_retired_offset "
            "next_ecology_outcome_offset next_ecology_state_offset "
            "queue_dispositions lifecycle admission_state poisoned native"
        ),
    )
)
