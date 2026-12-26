"""A decoded unpriced native account is admitted whole or refused by category.

Nothing here is market data: the account is opened once at a declared instant,
no bar is priced, and each refusal breaks one identity of the saved graph.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from uuid import UUID

import pytest

from liq.evolution.ecology.account_origin import (
    DepartureOrigin,
    LearnedOrigin,
)
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.adapters.native_account_codec import decode_native_state
from liq.evolution.ecology.adapters.native_account_validation import (
    validate_native_account,
)
from liq.evolution.ecology.checkpoint_state import AccountSnapshot, StateRefused
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID, PositionTarget
from tests.ecology.test_native_account_orders_admission import (
    _learned,
    _opened,
    _target,
)

Damage = Callable[
    [AccountSnapshot, st.NativeEcologyAccountState],
    tuple[AccountSnapshot, st.NativeEcologyAccountState],
]


def _fixture(queued: bool = False):  # noqa: ANN202
    account = _opened()
    if queued:
        account.queue_target(_target(account), origin=_learned(account))
    saved = account.snapshot()
    assert saved.native_fragment is not None
    return account, saved, decode_native_state(saved.native_fragment)


def _link(account, **changes: object) -> st.ExecutionLink:  # noqa: ANN001
    queued = st.OriginTarget(_target(account), _learned(account))
    base = st.ExecutionLink(
        0,
        queued,
        UUID(int=1),
        0,
        Decimal(1),
        Decimal(0),
        Decimal(1),
        (),
        (),
        0,
        0,
        0,
        0,
        0,
        0,
        "outstanding",
        None,
    )
    return replace(base, **changes)


def test_the_opened_account_is_admitted_with_and_without_a_queued_target() -> None:
    for queued in (False, True):
        account, saved, state = _fixture(queued)
        validate_native_account(saved, state, account.bindings)
        assert (state.queued_target is not None) is queued


def _cursor(
    state: st.NativeEcologyAccountState, **changes: object
) -> st.NativeEcologyAccountState:
    native = state.native
    return replace(
        state, native=replace(native, cursor=replace(native.cursor, **changes))
    )


CASES: list[tuple[str, str, Damage]] = [
    (
        "PROVENANCE",
        "saved profile",
        lambda s, n: (replace(s, accounting_profile="normalized_c03"), n),
    ),
    (
        "PROVENANCE",
        "saved version",
        lambda s, n: (replace(s, profile_schema_version=2), n),
    ),
    ("PROVENANCE", "saved owner", lambda s, n: (replace(s, agent_id="other"), n)),
    (
        "PROVENANCE",
        "outcome offset",
        lambda s, n: (s, replace(n, next_ecology_outcome_offset=1)),
    ),
    (
        "PROVENANCE",
        "state offset",
        lambda s, n: (s, replace(n, next_ecology_state_offset=0)),
    ),
    ("STATE", "state version", lambda s, n: (s, replace(n, schema_version=1))),
    ("STATE", "poisoned", lambda s, n: (s, replace(n, poisoned=True))),
    ("STATE", "counter", lambda s, n: (s, replace(n, next_parent_counter=-1))),
    ("STATE", "run identity", lambda s, n: (s, replace(n, run_id="elsewhere"))),
    ("STATE", "fill offset", lambda s, n: (s, replace(n, next_native_fill_offset=1))),
    (
        "STATE",
        "parent counter without link",
        lambda s, n: (s, replace(n, next_parent_counter=1)),
    ),
    (
        "STATE",
        "live parent without order",
        lambda s, n: (s, replace(n, live_parent_id=UUID(int=1))),
    ),
    (
        "PROVENANCE",
        "probe without link",
        lambda s, n: (
            s,
            replace(n, admission_state=st.TwoChildProbe(0, "first-admitted")),
        ),
    ),
    (
        "PROVENANCE",
        "origin owner",
        lambda s, n: (
            s,
            replace(
                n,
                lifecycle=st.Closing(
                    DepartureOrigin(0, n.observation.as_of, 1, 0, "other", 0)
                ),
            ),
        ),
    ),
    (
        "CLOCK",
        "opening clock context",
        lambda s, n: (
            s,
            replace(
                n,
                opening_clock=replace(
                    n.opening_clock, opened_as_of=None, opening_decision_index=1
                ),
            ),
        ),
    ),
    (
        "PROVENANCE",
        "opening mapping",
        lambda s, n: (
            s,
            replace(
                n, opening_clock=replace(n.opening_clock, mapping_identity="elsewhere")
            ),
        ),
    ),
    ("CLOCK", "opened without a state", lambda s, n: (replace(s, states=()), n)),
    (
        "OWNER",
        "pending without queue",
        lambda s, n: (
            replace(
                s,
                pending=PositionTarget(
                    s.agent_id, s.instrument, 0.5, s.states[-1].as_of
                ),
            ),
            n,
        ),
    ),
    ("STATE", "observation", lambda s, n: (s, replace(n, observation=None))),
    (
        "OWNER",
        "published state owner",
        lambda s, n: (
            replace(s, states=(replace(s.states[0], agent_id="other"),)),
            n,
        ),
    ),
    (
        "CLOCK",
        "native cursor index",
        lambda s, n: (s, _cursor(n, next_bar_index=5)),
    ),
    (
        "CLOCK",
        "native cursor has a last bar before any history",
        lambda s, n: (
            s,
            _cursor(n, last_bar_timestamp=n.opening_clock.first_period_start),
        ),
    ),
    (
        "CLOCK",
        "native cursor next bar",
        lambda s, n: (s, _cursor(n, next_bar_timestamp=None)),
    ),
    ("STATE", "saved equity", lambda s, n: (replace(s, equity=s.equity + 1.0), n)),
    (
        "STATE",
        "saved states",
        lambda s, n: (
            replace(s, states=(replace(s.states[0], equity=s.equity + 1.0),)),
            n,
        ),
    ),
    (
        "STATE",
        "closed without a mark",
        lambda s, n: (s, replace(n, lifecycle=st.Closed(0, n.observation.as_of))),
    ),
    (
        "STATE",
        "link without a native parent",
        lambda s, n: (s, replace(n, links=(_link(_opened()),), next_parent_counter=1)),
    ),
]


@pytest.mark.parametrize(
    "code,case,damage", CASES, ids=[f"{c}-{n}" for c, n, _ in CASES]
)
def test_a_damaged_graph_is_refused_with_its_category(
    code: str, case: str, damage: Damage
) -> None:
    account, saved, state = _fixture()
    saved, state = damage(saved, state)
    with pytest.raises(StateRefused) as caught:
        validate_native_account(saved, state, account.bindings)
    assert caught.value.reason == code


def test_a_queued_target_for_another_owner_is_refused_at_the_origin_graph() -> None:
    account, saved, state = _fixture(queued=True)
    foreign = st.OriginTarget(
        PositionTarget("other", state.instrument, 0.1, state.observation.as_of),
        LearnedOrigin(0, state.observation.as_of, 1, 0, "other", 0),
    )
    with pytest.raises(StateRefused) as caught:
        validate_native_account(
            saved, replace(state, queued_target=foreign), account.bindings
        )
    assert caught.value.reason == "PROVENANCE"


def test_the_book_role_is_refused_a_member_opening_clock() -> None:
    account, saved, state = _fixture(queued=True)
    with pytest.raises(StateRefused) as caught:
        validate_native_account(
            replace(saved, agent_id=BOOK_ACCOUNT_ID),
            replace(state, owner_id=BOOK_ACCOUNT_ID),
            account.bindings,
        )
    assert caught.value.reason == "CLOCK"
