"""A saved lifetime of accounts is refused, by category, when its identities disagree.

The snapshot is the one the lifetime-accounts checks already build: three
members, one closing, one departed, and no priced bar.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta

import pytest

from liq.evolution.ecology import agent
from liq.evolution.ecology.checkpoint_state import (
    AccountsSnapshot,
    StateRefused,
)
from liq.evolution.ecology.population_accounts import PopulationAccounts
from liq.evolution.ecology.types import PositionTarget
from tests.facts.test_agent_state import _lifetime_accounts

Damage = Callable[[AccountsSnapshot], AccountsSnapshot]
DEPARTED, CLOSING, LIVING = "departed", "first", "second"


def _restore(saved: AccountsSnapshot, **extra: object) -> PopulationAccounts:
    owner = _lifetime_accounts()
    population = owner.population
    assert isinstance(population, agent.PopulationState)
    return PopulationAccounts.restored(
        saved,
        population=agent.PopulationState.restored(population.snapshot()),
        sizer=owner.sizer,
        simulator=owner.simulator,
        **extra,
    )


def _member(saved: AccountsSnapshot, identity: str, **changes: object):  # noqa: ANN202
    return tuple(
        replace(m, **changes) if m.agent_id == identity else m for m in saved.members
    )


def _opened(saved: AccountsSnapshot, **opened: object) -> tuple:
    return tuple(
        (identity, opened.get(identity, at)) for identity, at in saved.opened_at
    )


CASES: list[tuple[str, str, Damage]] = [
    ("OWNER", "members unordered", lambda s: replace(s, members=s.members[::-1])),
    ("OWNER", "no members", lambda s: replace(s, members=())),
    ("OWNER", "opened unordered", lambda s: replace(s, opened_at=s.opened_at[::-1])),
    (
        "OWNER",
        "closing outside members",
        lambda s: replace(s, closing=("first", "zzz")),
    ),
    ("OWNER", "closing and closed", lambda s: replace(s, closing=(DEPARTED,))),
    ("OWNER", "living set", lambda s: replace(s, closing=())),
    (
        "CLOCK",
        "opened after the cursor",
        lambda s: replace(
            s,
            opened_at=_opened(
                s, **{CLOSING: s.cursor.previous_as_of + timedelta(days=1)}
            ),
        ),
    ),
    (
        "CLOCK",
        "opened without a first state",
        lambda s: replace(
            s,
            opened_at=_opened(
                s, **{CLOSING: s.cursor.previous_as_of - timedelta(days=1)}
            ),
        ),
    ),
    (
        "CLOCK",
        "closed before it opened",
        lambda s: replace(
            s,
            opened_at=_opened(s, **{DEPARTED: s.cursor.previous_as_of}),
            closed_at=((DEPARTED, s.cursor.previous_as_of - timedelta(days=1)),),
        ),
    ),
    (
        "CLOCK",
        "closed after the cursor",
        lambda s: replace(
            s, closed_at=((DEPARTED, s.cursor.previous_as_of + timedelta(days=1)),)
        ),
    ),
    (
        "CLOCK",
        "closed with a pending target",
        lambda s: replace(
            s,
            members=_member(
                s,
                DEPARTED,
                pending=PositionTarget(
                    DEPARTED, s.instrument, 0.0, s.cursor.previous_as_of
                ),
            ),
        ),
    ),
    (
        "CLOCK",
        "closed without a state",
        lambda s: replace(s, members=_member(s, DEPARTED, states=())),
    ),
    (
        "STATE",
        "member instrument",
        lambda s: replace(s, members=_member(s, LIVING, instrument="elsewhere")),
    ),
    ("STATE", "opening equity", lambda s: replace(s, opening_equity=0.0)),
    (
        "STATE",
        "opening equity not finite",
        lambda s: replace(s, opening_equity=float("nan")),
    ),
]


def test_the_unharmed_lifetime_restores() -> None:
    saved = _lifetime_accounts().snapshot()
    assert _restore(saved).snapshot() == saved


@pytest.mark.parametrize(
    "code,case,damage", CASES, ids=[f"{c}-{n}" for c, n, _ in CASES]
)
def test_a_lifetime_with_disagreeing_identities_is_refused(
    code: str, case: str, damage: Damage
) -> None:
    saved = damage(_lifetime_accounts().snapshot())
    with pytest.raises(StateRefused) as caught:
        _restore(saved)
    assert caught.value.reason == code


def test_opening_clocks_without_a_native_selection_are_refused_as_provenance() -> None:
    saved = _lifetime_accounts().snapshot()
    with pytest.raises(StateRefused) as caught:
        _restore(saved, opening_clocks={})
    assert caught.value.reason == "PROVENANCE"
