"""Shared actual-port admission for native restoration callers."""

from liq.evolution.ecology.accounts import IntentFormer
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.logctx import RunLog
from liq.evolution.ecology.ports import ExecutionSimulator, RiskSizer
from liq.evolution.ecology.step import DecisionStep

from .native_account_bindings import NativeAccountBindings


def _require_restore_inputs(
    saved: AccountSnapshot,
    b: NativeAccountBindings,
    *,
    agent: IntentFormer,
    sizer: RiskSizer,
    simulator: ExecutionSimulator,
    step: DecisionStep | None,
    log: RunLog,
) -> None:
    """Preserve original identity/cursor checks before candidate construction."""
    if (
        agent is not b.opening.agent
        or sizer is not b.opening.sizer
        or simulator is not b.cost_presentation
        or log is not b.opening.log
        or (step is not None and step is not b.opening.step)
        or b.opening.step.snapshot() != saved.cursor
    ):
        raise StateRefused("PROVENANCE")
