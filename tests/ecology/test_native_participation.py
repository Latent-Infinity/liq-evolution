"""Matcher-emitted partial fills flow through the native route only when declared.

Nothing here is market data: the rig prices declared constant bars of volume
1000, so the figures describe the rig and no instrument.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from liq.evolution.ecology.adapters import native_account as native
from liq.evolution.ecology.adapters import native_account_execution as ex
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.sim.config import ParticipationConfig
from tests.ecology.native_rig import Rig

# rate 0.002 of a 1000-share bar offers 2 shares; 0.5 exposure on 1000 at 100 is 5.
DECLARED = ParticipationConfig(rate=Decimal("0.002"), lot=Decimal(1))
PARTICIPATION = "native_fifo_ecology_venue_participation_v1"


def test_declared_participation_fills_a_parent_across_bars() -> None:
    rig = Rig(participation=DECLARED)
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1)
    link = rig.account._live_parent
    assert link is not None
    assert (link.executed_quantity, link.remaining_quantity) == (2, 3)
    assert link.disposition == "outstanding"
    rig.go(2)
    rig.go(3)
    assert rig.account._live_parent is None
    link = rig.account._links[0]
    assert (link.executed_quantity, link.remaining_quantity) == (5, 0)
    assert link.disposition == "filled"
    assert len(link.fill_ids) == 3
    assert len(rig.account.fills) == 3


def test_the_declared_profile_is_captured_mid_residual() -> None:
    rig = Rig(participation=DECLARED)
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1)
    assert rig.account.snapshot().accounting_profile == PARTICIPATION
    assert rig.bindings.context.participation == DECLARED


def test_undeclared_runs_keep_the_existing_profile_and_whole_fills() -> None:
    rig = Rig()
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1)
    assert rig.account._links[0].executed_quantity == 5
    assert rig.account.snapshot().accounting_profile == "native_fifo_ecology_venue"


def test_profile_of_follows_the_declaration() -> None:
    assert st.profile_of(Rig().bindings.context) == "native_fifo_ecology_venue"
    assert st.profile_of(Rig(participation=DECLARED).bindings.context) == PARTICIPATION


@pytest.mark.parametrize("declared", [True, False])
def test_a_profile_that_disagrees_with_the_declaration_is_refused(
    declared: bool,
) -> None:
    rig = Rig(participation=DECLARED if declared else None)
    wrong = "native_fifo_ecology_venue" if declared else PARTICIPATION
    with pytest.raises(StateRefused, match="^PROVENANCE$"):
        native.NativeEcologyAccount.begin(
            replace(rig.bindings, profile=wrong), fresh_simulator=rig.simulator
        )


def test_the_factory_creates_and_restores_a_declared_account_mid_residual() -> None:
    from tests.ecology.test_native_account_factory import _api

    rig = Rig(participation=DECLARED)
    rig.go(0)
    rig.queue(0, 0.5)
    rig.go(1)
    factory = _api().NativeAccountFactory(
        rig.bindings.cost_presentation,
        rig.bindings.context,
        rig.simulator.config,
        rig.bindings.fx_rates,
    )
    created = factory.create(rig.bindings.opening, clock=rig.bindings.opening_clock)
    assert created.simulator is rig.bindings.cost_presentation
    assert created.bindings.profile == PARTICIPATION
    saved = rig.account.snapshot()
    restored = factory.restore(
        saved, opening=rig.bindings.opening, clock=rig.bindings.opening_clock
    )
    assert restored.snapshot() == saved
    assert restored._live_parent == rig.account._live_parent


def test_a_declared_snapshot_does_not_restore_under_an_undeclared_context() -> None:
    from tests.ecology.test_native_account_factory import _api

    declared, bare = Rig(participation=DECLARED), Rig()
    declared.go(0)
    declared.queue(0, 0.5)
    declared.go(1)
    factory = _api().NativeAccountFactory(
        bare.bindings.cost_presentation,
        bare.bindings.context,
        bare.simulator.config,
        bare.bindings.fx_rates,
    )
    with pytest.raises(StateRefused):
        factory.restore(
            declared.account.snapshot(),
            opening=bare.bindings.opening,
            clock=bare.bindings.opening_clock,
        )


def test_a_declared_participation_leaves_a_closing_account_no_structural_bound() -> (
    None
):
    plain, declared = Rig(), Rig(participation=DECLARED)
    assert (
        ex.closing_steps_bound(plain.bindings.cost_presentation, plain.bindings.context)
        == 1
    )
    assert (
        ex.closing_steps_bound(
            declared.bindings.cost_presentation, declared.bindings.context
        )
        is None
    )
