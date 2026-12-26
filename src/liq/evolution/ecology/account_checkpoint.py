"""Detached validation of one account checkpoint before binding a live owner."""

import math
from typing import assert_never

from .checkpoint_state import AccountSnapshot, StateRefused, within_clock
from .ports import ExecutionSimulator
from .step import DecisionStep
from .types import Fill, NotFilled, UtcTimestamp


def _validate_account_restore(
    saved: AccountSnapshot, *, step: DecisionStep | None, simulator: ExecutionSimulator
) -> DecisionStep:
    """Validate without mutating the saved account, provider, or supplied shared clock."""
    if (
        saved.accounting_profile != "normalized_c03"
        or type(saved.profile_schema_version) is not int
        or saved.profile_schema_version != 1
        or saved.native_fragment is not None
    ):
        raise StateRefused("PROFILE")
    if not all(
        math.isfinite(value) for value in (saved.equity, saved.held, saved.charged)
    ):
        raise StateRefused("STATE")
    restored_step = DecisionStep.restored(saved.cursor)
    if step is not None:
        if step.snapshot() != saved.cursor:
            raise StateRefused("CLOCK")
        restored_step = step
    if saved.pending is not None and (
        saved.pending.agent_id != saved.agent_id
        or saved.pending.instrument != saved.instrument
        or not math.isfinite(saved.pending.target_exposure)
    ):
        raise StateRefused("OWNER")
    clock = saved.cursor.previous_as_of
    if saved.pending is not None and (clock is None or saved.pending.as_of != clock):
        raise StateRefused("CLOCK")
    validate_account_history(saved, simulator)
    return restored_step


def validate_account_history(
    saved: AccountSnapshot, simulator: ExecutionSimulator
) -> None:
    """Validate owner-local published histories without choosing an execution profile."""
    clock = saved.cursor.previous_as_of
    for record in (*saved.states, *saved.fills, *saved.rejections, *saved.events):
        if record.agent_id != saved.agent_id:
            raise StateRefused("OWNER")
        if not within_clock(record.as_of, clock):
            raise StateRefused("CLOCK")
    if any(
        later.as_of <= earlier.as_of
        for earlier, later in zip(saved.states, saved.states[1:], strict=False)
    ):
        raise StateRefused("CLOCK")
    predecessors: dict[UtcTimestamp, UtcTimestamp | None] = {}
    previous_as_of: UtcTimestamp | None = None
    for state in saved.states:
        if set(state.exposures) != {saved.instrument}:
            raise StateRefused("OWNER")
        if not all(
            math.isfinite(value)
            for value in (
                state.equity,
                state.costs_charged,
                *state.exposures.values(),
            )
        ):
            raise StateRefused("STATE")
        predecessors[state.as_of] = previous_as_of
        previous_as_of = state.as_of
    for event in saved.events:
        if (
            event.as_of not in predecessors
            or event.consumed_as_of != predecessors[event.as_of]
        ):
            raise StateRefused("CLOCK")
    if saved.states:
        latest = saved.states[-1]
        if (saved.equity, saved.held, saved.charged) != (
            latest.equity,
            latest.exposures[saved.instrument],
            latest.costs_charged,
        ):
            raise StateRefused("STATE")
    if any(
        fill.cost_scenario_id != simulator.cost_provenance().cost_scenario_id
        for fill in saved.fills
    ):
        raise StateRefused("STATE")
    for fill in saved.fills:
        if fill.instrument != saved.instrument:
            raise StateRefused("OWNER")
        match fill:
            case Fill():
                values = (
                    fill.requested_exposure,
                    fill.filled_exposure,
                    fill.price,
                    fill.cost,
                )
            case NotFilled():
                values = (fill.requested_exposure, fill.held_exposure)
            case unreachable:
                assert_never(unreachable)
        if not all(math.isfinite(value) for value in values):
            raise StateRefused("STATE")
