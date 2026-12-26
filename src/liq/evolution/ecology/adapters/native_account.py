"""An explicit ecology owner backed by one authoritative native FIFO session."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from liq.evolution.ecology.account_snapshot_capture import AccountSnapshotCapture
from liq.evolution.ecology.account_state import _detached_state
from liq.evolution.ecology.accounts import IntentFormer
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.logctx import SILENT, RunLog
from liq.evolution.ecology.ports import ExecutionSimulator, RiskSizer
from liq.evolution.ecology.step import DecisionStep
from liq.sim.continuation import ExecutionProfile, SimulatorSession
from liq.sim.continuation_work import ContinuationWork
from liq.sim.simulator import Simulator

from . import native_account_state as st
from .native_account_bindings import (
    AccountOpening as AccountOpening,
)
from .native_account_bindings import (
    NativeAccountAdvance as NativeAccountAdvance,
)
from .native_account_bindings import (
    NativeAccountBindings as NativeAccountBindings,
)
from .native_account_capture import native_encoding_bound
from .native_account_codec import (
    _captured_bytes,
    encode_native_state,
    validate_native_account,
)
from .native_account_codec import decode_native_state as decode_native_state
from .native_account_execution import _NativeExecution
from .native_account_restore import _require_restore_inputs
from .native_account_state import ActingPoint as ActingPoint
from .native_account_state import FirstHalf as FirstHalf
from .native_account_state import LearnedOrigin as LearnedOrigin
from .native_account_state import RemainingHalf as RemainingHalf


class NativeEcologyAccount(_NativeExecution):
    """Own the actual session; inherited scalars are its observation, never a ledger."""

    def __init__(
        self, bindings: NativeAccountBindings, session: SimulatorSession
    ) -> None:
        opening = bindings.opening
        super().__init__(
            opening.agent,
            opening.instrument,
            opening.sizer,
            bindings.cost_presentation,
            opening.opening_equity,
            log=opening.log,
            step=opening.step,
        )
        self.bindings = bindings
        self._session = session
        self._queued: st.OriginTarget | None = None
        self._links: list[st.ExecutionLink] = []
        self._queue_dispositions: list[st.QueueDisposition] = []
        self._valuation: st.UnmarkedFlat | st.MarkedClose = st.UnmarkedFlat(
            bindings.opened_as_of
        )
        self._lifecycle: st.Active | st.Closing | st.Closed = st.Active()
        self._admission: st.ProductionWhole | st.TwoChildProbe = st.ProductionWhole()
        self._live_parent: st.ExecutionLink | None = None
        self._fill_offset = self._rejection_offset = self._retired_offset = 0
        self._poisoned = False
        if bindings.opened_as_of is not None:
            self.opened_at(bindings.opened_as_of)

    @classmethod
    def begin(
        cls,
        bindings: NativeAccountBindings,
        *,
        fresh_simulator: Simulator,
        work: ContinuationWork | None = None,
    ) -> NativeEcologyAccount:
        expected = bindings.cost_presentation.resolved_provider_config()
        provider, account = (
            fresh_simulator.provider_config,
            fresh_simulator.account_state,
        )
        capital = Decimal(str(bindings.opening.opening_equity))
        if (
            type(bindings.schema_version) is not int
            or bindings.schema_version != 1
            or bindings.profile != st.profile_of(bindings.context)
            or bindings.context.execution_profile
            != ExecutionProfile.NATIVE_FIFO_ECOLOGY_VENUE
            or (bindings.run_id, bindings.owner_id, bindings.instrument)
            != (
                bindings.context.run_id,
                bindings.context.owner_id,
                bindings.context.instrument,
            )
            or bindings.owner_id != bindings.opening.agent.agent_id
            or bindings.instrument != bindings.opening.instrument
            or bindings.context.cost_scenario_id
            != bindings.cost_presentation.cost_scenario_id
            or (
                provider.name,
                provider.fee_model,
                provider.fee_params,
                provider.slippage_model,
                provider.slippage_params,
            )
            != (
                expected.name,
                expected.fee_model,
                expected.fee_params,
                expected.slippage_model,
                expected.slippage_params,
            )
            or provider.account_currency != "USD"
            or account.account_currency != "USD"
            or account.cash != capital
            or fresh_simulator.config.initial_capital != capital
            or capital <= 0
            or account.positions
            or account.unsettled_cash
            or account.settlement_queue
            or dict(bindings.context.input_bindings).get("ecology_native_mapping")
            != bindings.mapping_identity
        ):
            raise StateRefused("PROVENANCE")
        session = SimulatorSession.begin(
            fresh_simulator,
            bindings.context,
            next_bar_index=bindings.initial_native_index,
            next_bar_timestamp=bindings.first_period_start,
            **({} if work is None else {"work": work}),
        )
        return cls(bindings, session)

    @property
    def is_closing(self) -> bool:
        """Read the actual local lifecycle without materializing cumulative history."""
        self._ready()
        return isinstance(self._lifecycle, st.Closing)

    def snapshot(
        self, *, capture: AccountSnapshotCapture | None = None
    ) -> AccountSnapshot:
        self._ready()
        self._poisoned = True
        saved = replace(super().snapshot(), accounting_profile=self.bindings.profile)
        native = (
            self._session.snapshot()
            if capture is None
            else self._session.snapshot_candidate()
        )
        state = st.NativeEcologyAccountState(
            2,
            self.bindings.profile,
            self.bindings.run_id,
            self.agent.agent_id,
            self.instrument,
            self.bindings.opening_clock,
            self._valuation,
            saved.states[-1] if saved.states else None,
            self._queued,
            tuple(self._links),
            None if self._live_parent is None else self._live_parent.native_parent_id,
            len(self._links),
            self._fill_offset,
            self._rejection_offset,
            self._retired_offset,
            len(self.fills),
            len(self.states),
            tuple(self._queue_dispositions),
            self._lifecycle,
            self._admission,
            False,
            native,
        )
        if capture is None:
            validate_native_account(saved, state, self.bindings)
            saved = replace(saved, native_fragment=encode_native_state(state))
        else:
            bound = native_encoding_bound(state, fx_rates=self.bindings.fx_rates)
            with capture.encoding(bound) as credit:
                validate_native_account(saved, state, self.bindings)
                fragment = _captured_bytes(state)
                credit.retain(fragment)
                saved = replace(saved, native_fragment=fragment)
                del state, native, fragment
        self._poisoned = False
        return saved

    @classmethod
    def restored(
        cls,
        saved: AccountSnapshot,
        *,
        agent: IntentFormer,
        sizer: RiskSizer,
        simulator: ExecutionSimulator,
        step: DecisionStep | None = None,
        log: RunLog = SILENT,
        native_bindings: NativeAccountBindings | None = None,
    ) -> NativeEcologyAccount:
        if native_bindings is None or saved.native_fragment is None:
            raise StateRefused("PROVENANCE")
        b = native_bindings
        _require_restore_inputs(
            saved, b, agent=agent, sizer=sizer, simulator=simulator, step=step, log=log
        )
        state = decode_native_state(saved.native_fragment)
        return cls._restored(saved, state, b)

    @classmethod
    def _restored(
        cls,
        saved: AccountSnapshot,
        state: st.NativeEcologyAccountState,
        b: NativeAccountBindings,
        *,
        work: ContinuationWork | None = None,
    ) -> NativeEcologyAccount:
        validate_native_account(saved, state, b)
        candidate = cls(
            b,
            SimulatorSession.restore(
                state.native,
                expected_context=b.context,
                **({} if work is None else {"work": work}),
            ),
        )
        candidate.states, candidate.fills = (
            [_detached_state(value) for value in saved.states],
            list(saved.fills),
        )
        candidate.rejections, candidate.events = (
            list(saved.rejections),
            list(saved.events),
        )
        candidate.equity, candidate.held, candidate.charged, candidate.pending = (
            saved.equity,
            saved.held,
            saved.charged,
            saved.pending,
        )
        candidate._queued, candidate._links = state.queued_target, list(state.links)
        candidate._live_parent = next(
            (
                link
                for link in state.links
                if link.native_parent_id == state.live_parent_id
            ),
            None,
        )
        candidate._valuation, candidate._lifecycle, candidate._admission = (
            state.valuation,
            state.lifecycle,
            state.admission_state,
        )
        candidate._queue_dispositions = list(state.queue_dispositions)
        (
            candidate._fill_offset,
            candidate._rejection_offset,
            candidate._retired_offset,
        ) = (
            state.next_native_fill_offset,
            state.next_native_rejection_offset,
            state.next_native_retired_offset,
        )
        return candidate
