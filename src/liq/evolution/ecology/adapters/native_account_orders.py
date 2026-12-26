"""Native target admission and departure ownership."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import assert_never

from liq.evolution.ecology.account_state import _EvaluationAccount
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import PositionTarget
from liq.sim.continuation import SimulatorSession

from . import native_account_state as st
from .native_account_bindings import NativeAccountBindings, validate_owner_origin
from .native_account_state import FirstHalf, RemainingHalf


class _NativeOrders(_EvaluationAccount):
    """Hold the single native order frontier and its admission/lifecycle commands."""

    bindings: NativeAccountBindings

    _session: SimulatorSession

    _queued: st.OriginTarget | None

    _links: list[st.ExecutionLink]

    _queue_dispositions: list[st.QueueDisposition]

    _valuation: st.UnmarkedFlat | st.MarkedClose

    _lifecycle: st.Active | st.Closing | st.Closed

    _admission: st.ProductionWhole | st.TwoChildProbe

    _live_parent: st.ExecutionLink | None

    _fill_offset: int

    _rejection_offset: int

    _retired_offset: int

    _poisoned: bool

    def _ready(self) -> None:
        if self._poisoned:
            raise StateRefused("STATE")

    def queue_target(
        self, target: PositionTarget | None, *, origin: st.TargetOrigin | None = None
    ) -> None:
        self._ready()
        match self._lifecycle:
            case st.Active():
                pass
            case st.Closing() | st.Closed():
                raise StateRefused("STATE")
            case unreachable:
                assert_never(unreachable)
        if origin is None:
            raise StateRefused("PROVENANCE")
        offered = None if target is None else st.OriginTarget(target, origin)
        if target is not None and (target.agent_id, target.instrument) != (
            self.agent.agent_id,
            self.instrument,
        ):
            raise StateRefused("OWNER")
        validate_owner_origin(self.agent.agent_id, origin)
        if self._queued is not None:
            self._queue_dispositions.append(
                st.QueueDisposition(
                    self._queued,
                    offered,
                    origin.decision_index,
                    origin.as_of,
                    "withdrawn" if offered is None else "superseded",
                )
            )
        self._queued, self.pending = offered, target

    def _preflight_admission(
        self, command: st.WholeParent | FirstHalf | RemainingHalf
    ) -> None:
        """Refuse an invalid probe command before any native mutation or dirty region."""
        match command:
            case st.WholeParent():
                return
            case FirstHalf():
                if self._links or self._live_parent is not None or self._queued is None:
                    raise StateRefused("PROVENANCE")
            case RemainingHalf():
                link = self._live_parent
                match self._admission:
                    case st.TwoChildProbe(parent_counter=counter, phase="first-filled"):
                        if (
                            counter != 0
                            or link is None
                            or link.parent_counter != counter
                            or len(link.child_ids) != 1
                            or link.executed_quantity <= 0
                            or link.remaining_quantity <= 0
                            or link.executed_quantity + link.remaining_quantity
                            != link.original_quantity
                        ):
                            raise StateRefused("PROVENANCE")
                    case st.ProductionWhole() | st.TwoChildProbe():
                        raise StateRefused("PROVENANCE")
                    case unreachable:
                        assert_never(unreachable)
            case unreachable:
                assert_never(unreachable)

    def _resolve_admission(
        self, command: st.WholeParent | FirstHalf | RemainingHalf
    ) -> st.WholeParent | FirstHalf | RemainingHalf:
        """Turn an advisory command into the strict one this account can honour."""
        match command:
            case FirstHalf(when_eligible=True):
                eligible = (
                    not self._links
                    and self._live_parent is None
                    and self._queued is not None
                )
                return FirstHalf() if eligible else st.WholeParent()
            case RemainingHalf(when_eligible=True):
                link = self._live_parent
                match self._admission:
                    case st.TwoChildProbe(phase="first-filled") if (
                        link is not None and link.remaining_quantity > 0
                    ):
                        return RemainingHalf()
                    case _:
                        return st.WholeParent()
            case _:
                return command

    def _admit(self, command: st.WholeParent | FirstHalf | RemainingHalf) -> None:
        match command:
            case st.WholeParent():
                return
            case FirstHalf():
                link = self._live_parent
                if link is None or link.parent_counter != 0 or link.child_ids:
                    raise StateRefused("PROVENANCE")
                quantity = link.original_quantity / 2
                self._admission = st.TwoChildProbe(0, "first-admitted")
            case RemainingHalf():
                link = self._live_parent
                assert link is not None
                quantity = link.remaining_quantity
            case unreachable:
                assert_never(unreachable)
        child = self._session.admit_slice(link.native_parent_id, quantity=quantity)
        self._live_parent = replace(
            link, child_ids=link.child_ids + (child.client_order_id,)
        )
        self._links[-1] = self._live_parent

    def close(
        self, as_of: datetime, *, origin: st.DepartureOrigin | None = None
    ) -> None:
        """Cancel the actual residual, then hold the departure's next-bar flat target."""
        self._ready()
        match self._lifecycle:
            case st.Active():
                pass
            case st.Closing() | st.Closed():
                raise StateRefused("STATE")
            case unreachable:
                assert_never(unreachable)
        if (
            origin is None
            or (origin.agent_id, origin.as_of) != (self.agent.agent_id, as_of)
            or not self.states
            or self.states[-1].as_of != as_of
        ):
            raise StateRefused("PROVENANCE")
        validate_owner_origin(self.agent.agent_id, origin)
        self._poisoned = True
        if self._live_parent is not None:
            link = self._live_parent
            self._session.cancel(link.native_parent_id, reason="ecology_departure")
            self._links[-1] = replace(
                link, disposition="cancelled", retirement_reason="ecology_departure"
            )
            self._live_parent = None
            self._retired_offset += 1
        flat = PositionTarget(self.agent.agent_id, self.instrument, 0.0, as_of)
        offered = st.OriginTarget(flat, origin)
        if self._queued is not None:
            self._queue_dispositions.append(
                st.QueueDisposition(
                    self._queued, offered, origin.decision_index, as_of, "departure"
                )
            )
        self._queued, self.pending = offered, flat
        self._lifecycle = st.Closing(origin)
        self._poisoned = False
