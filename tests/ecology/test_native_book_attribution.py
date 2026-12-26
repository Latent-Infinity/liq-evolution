"""Native book execution evidence is admitted whole or refused by category.

Nothing here is market data: the quantities are declared round figures chosen so
every identity the module checks holds by hand arithmetic, and each refusal
breaks exactly one of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType
from uuid import UUID

import pytest

from liq.evolution.ecology.account_factory import (
    AccountBar,
    BookExecutionFill,
    NativeBookExecution,
)
from liq.evolution.ecology.account_origin import BookOrigin
from liq.evolution.ecology.book_ledger import BookLedger
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.native_book import gross
from liq.evolution.ecology.types import BOOK_ACCOUNT_ID, AccountState, Bar

INSTRUMENT = "DECLARED-1"
START = datetime(2001, 1, 1, tzinfo=UTC)
END = START + timedelta(minutes=1)
HASH = "a" * 64
TAU = 1.0e-12
D = Decimal


def _ledger(**changes: object) -> BookLedger:
    base = BookLedger(
        instrument=INSTRUMENT,
        band=0.0,
        cost_scenario_id="declared",
        one_side_rate=0.0,
        equity=100.0,
        held=0.0,
        costs_charged=0.0,
        close=None,
        high_water_mark=100.0,
        de_risk_latched=False,
    )
    return replace(base, **changes)


def _bar() -> Bar:
    return Bar(INSTRUMENT, START, END, 10.0, 11.0, 10.0, 11.0, 1.0)


def _origin(**changes: object) -> BookOrigin:
    base = BookOrigin(0, START, 1, 0, BOOK_ACCOUNT_ID, (("member", 0),))
    return replace(base, **changes)


def _fill(**changes: object) -> BookExecutionFill:
    base = BookExecutionFill(
        UUID(int=1), UUID(int=2), UUID(int=3), _origin(), D(2), D(10), D(1)
    )
    return replace(base, **changes)


def _evidence(**changes: object) -> NativeBookExecution:
    base = NativeBookExecution(
        owner_id=BOOK_ACCOUNT_ID,
        instrument=INSTRUMENT,
        decision_index=1,
        native_bar_index=1,
        period_start=START,
        period_end=END,
        source_content_hash=HASH,
        mapping_identity=HASH,
        fx_identity=HASH,
        previous_native_index=None,
        previous_period_end=None,
        previous_unit_close=None,
        unit_open=D(10),
        unit_close=D(11),
        prior_quantity=D(0),
        post_quantity=D(2),
        opening_equity=D(100),
        closing_equity=D(101),
        commissions_before=D(0),
        commissions_after=D(1),
        fills=(_fill(),),
    )
    return replace(base, **changes)


def _account(**changes: object) -> AccountState:
    base = AccountState(
        BOOK_ACCOUNT_ID, END, 101.0, MappingProxyType({INSTRUMENT: 22.0 / 101.0}), 1.0
    )
    return replace(base, **changes)


def _run(
    evidence: NativeBookExecution | None = None,
    *,
    ledger: BookLedger | None = None,
    account: AccountState | None = None,
    bar: Bar | None = None,
    tau: float = TAU,
) -> Decimal:
    current = AccountBar(
        account or _account(), False, _evidence() if evidence is None else evidence
    )
    return gross(ledger or _ledger(), current, bar or _bar(), tau_bar=tau)


def _resumed(**changes: object) -> dict[str, object]:
    """A second native bar: the previous bar closed at 10 holding nothing."""
    base: dict[str, object] = {
        "previous_native_index": 0,
        "previous_period_end": START,
        "previous_unit_close": D(10),
    }
    return base | changes


def test_first_native_bar_gross_is_the_held_move_plus_fill_slippage() -> None:
    # 2 units bought at the open price, then marked 1 higher: gross 2.
    assert _run() == D(2)


def test_resumed_bar_adds_the_overnight_gap_on_the_prior_quantity() -> None:
    # 1 unit carried over a 10 -> 10.5 gap, sold flat at the open price.
    gap_fill = _fill(signed_quantity=D(-1), account_currency_price=D("10.5"))
    evidence = _evidence(
        **_resumed(previous_unit_close=D(10)),
        unit_open=D("10.5"),
        unit_close=D(11),
        prior_quantity=D(1),
        post_quantity=D(0),
        commissions_after=D(1),
        opening_equity=D("100.5"),
        closing_equity=D("100.5"),
        fills=(gap_fill,),
    )
    ledger = _ledger(close=10.0, held=10.0 / 100.0)
    account = _account(equity=100.5, exposures=MappingProxyType({INSTRUMENT: 0.0}))
    result = _run(evidence, ledger=ledger, account=account)
    assert result == D("0.5")


def test_absent_native_evidence_is_refused_as_profile() -> None:
    current = AccountBar(_account(), False, None)
    with pytest.raises(StateRefused) as caught:
        gross(_ledger(), current, _bar(), tau_bar=TAU)
    assert caught.value.reason == "PROFILE"


def test_evidence_of_a_subclass_is_refused_as_profile() -> None:
    class Imitation(NativeBookExecution):
        pass

    imitation = Imitation(
        **{f.name: getattr(_evidence(), f.name) for f in fields(_evidence())}
    )
    with pytest.raises(StateRefused) as caught:
        _run(imitation)
    assert caught.value.reason == "PROFILE"


_REFUSALS: list[tuple[str, str, Callable[[], dict[str, object]]]] = [
    ("PROVENANCE", "owner", lambda: {"evidence": _evidence(owner_id="agent")}),
    (
        "PROVENANCE",
        "account agent",
        lambda: {"account": _account(agent_id="agent")},
    ),
    (
        "PROVENANCE",
        "evidence instrument",
        lambda: {"evidence": _evidence(instrument="OTHER")},
    ),
    (
        "PROVENANCE",
        "bar instrument",
        lambda: {"bar": replace(_bar(), instrument="OTHER")},
    ),
    (
        "PROVENANCE",
        "period",
        lambda: {"evidence": _evidence(period_end=END + timedelta(minutes=1))},
    ),
    (
        "PROVENANCE",
        "observation clock",
        lambda: {"account": _account(as_of=START)},
    ),
    (
        "PROVENANCE",
        "exposure set",
        lambda: {
            "account": _account(
                exposures=MappingProxyType({INSTRUMENT: 0.2, "OTHER": 0.0})
            )
        },
    ),
    ("PROVENANCE", "fills list", lambda: {"evidence": _evidence(fills=[_fill()])}),
    (
        "PROVENANCE",
        "decision counter",
        lambda: {"evidence": _evidence(decision_index=True)},
    ),
    (
        "PROVENANCE",
        "native counter",
        lambda: {"evidence": _evidence(native_bar_index=-1)},
    ),
    (
        "PROVENANCE",
        "hash length",
        lambda: {"evidence": _evidence(source_content_hash="a" * 63)},
    ),
    (
        "PROVENANCE",
        "hash alphabet",
        lambda: {"evidence": _evidence(fx_identity="A" * 64)},
    ),
    (
        "PROVENANCE",
        "hash type",
        lambda: {"evidence": _evidence(mapping_identity=b"a" * 64)},
    ),
    (
        "PROVENANCE",
        "fill type",
        lambda: {"evidence": _evidence(fills=("fill",))},
    ),
    (
        "PROVENANCE",
        "fill origin type",
        lambda: {"evidence": _evidence(fills=(_fill(parent_origin=object()),))},
    ),
    (
        "PROVENANCE",
        "fill identity type",
        lambda: {"evidence": _evidence(fills=(_fill(fill_id="3"),))},
    ),
    (
        "PROVENANCE",
        "duplicate fill",
        lambda: {"evidence": _evidence(fills=(_fill(), _fill()))},
    ),
    (
        "PROVENANCE",
        "foreign book origin",
        lambda: {
            "evidence": _evidence(fills=(_fill(parent_origin=_origin(book_id="x")),))
        },
    ),
    (
        "PROVENANCE",
        "origin not before native bar",
        lambda: {
            "evidence": _evidence(
                fills=(_fill(parent_origin=_origin(native_origin_index=1)),)
            )
        },
    ),
    (
        "PROVENANCE",
        "origin matures after decision",
        lambda: {
            "evidence": _evidence(
                decision_index=0,
                fills=(_fill(),),
            )
        },
    ),
    (
        "PROVENANCE",
        "origin after bar start",
        lambda: {
            "evidence": _evidence(
                fills=(_fill(parent_origin=_origin(as_of=END)),),
            )
        },
    ),
    (
        "PROVENANCE",
        "book member among members",
        lambda: {
            "evidence": _evidence(
                fills=(
                    _fill(
                        parent_origin=_origin(member_revisions=((BOOK_ACCOUNT_ID, 0),))
                    ),
                )
            )
        },
    ),
    (
        "CLOCK",
        "naive period",
        lambda: {
            "evidence": _evidence(
                period_start=START.astimezone(timezone(timedelta(hours=1)))
            ),
        },
    ),
    (
        "CLOCK",
        "partial previous",
        lambda: {"evidence": _evidence(previous_native_index=0)},
    ),
    (
        "CLOCK",
        "previous index gap",
        lambda: {
            "evidence": _evidence(**_resumed(previous_native_index=5)),
            "ledger": _ledger(close=10.0),
        },
    ),
    (
        "CLOCK",
        "previous overlaps bar",
        lambda: {
            "evidence": _evidence(**_resumed(previous_period_end=END)),
            "ledger": _ledger(close=10.0),
        },
    ),
    (
        "CLOCK",
        "previous clock zone",
        lambda: {
            "evidence": _evidence(
                **_resumed(previous_period_end=START.replace(tzinfo=None))
            ),
            "ledger": _ledger(close=10.0),
        },
    ),
    (
        "STATE",
        "decimal type",
        lambda: {"evidence": _evidence(unit_close=11.0)},
    ),
    (
        "STATE",
        "decimal finite",
        lambda: {"evidence": _evidence(unit_open=D("NaN"))},
    ),
    (
        "STATE",
        "account float type",
        lambda: {"account": _account(equity=101)},
    ),
    (
        "STATE",
        "account float finite",
        lambda: {"account": _account(costs_charged=float("inf"))},
    ),
    (
        "STATE",
        "unit open positive",
        lambda: {"evidence": _evidence(unit_open=D(0))},
    ),
    (
        "STATE",
        "closing equity",
        lambda: {"evidence": _evidence(closing_equity=D(102))},
    ),
    (
        "STATE",
        "charged after",
        lambda: {"evidence": _evidence(commissions_after=D(2))},
    ),
    (
        "STATE",
        "charged before",
        lambda: {"ledger": _ledger(costs_charged=0.5)},
    ),
    (
        "STATE",
        "first bar ledger already closed",
        lambda: {"ledger": _ledger(close=10.0)},
    ),
    (
        "STATE",
        "first bar ledger already held",
        lambda: {"ledger": _ledger(held=0.1)},
    ),
    (
        "STATE",
        "first bar opening equity",
        lambda: {"evidence": _evidence(opening_equity=D(99))},
    ),
    (
        "STATE",
        "resumed ledger has no close",
        lambda: {"evidence": _evidence(**_resumed())},
    ),
    (
        "STATE",
        "previous close not decimal",
        lambda: {
            "evidence": _evidence(**_resumed(previous_unit_close=10.0)),
            "ledger": _ledger(close=10.0),
        },
    ),
    (
        "STATE",
        "previous close not finite",
        lambda: {
            "evidence": _evidence(**_resumed(previous_unit_close=D("Infinity"))),
            "ledger": _ledger(close=10.0),
        },
    ),
    (
        "STATE",
        "ledger equity not finite",
        lambda: {"ledger": _ledger(equity=float("inf"))},
    ),
    ("STATE", "tolerance not positive", lambda: {"tau": 0.0}),
    (
        "STATE",
        "closing notional disagrees with exposure",
        lambda: {"account": _account(exposures=MappingProxyType({INSTRUMENT: 0.5}))},
    ),
    (
        "STATE",
        "opening notional disagrees with ledger held",
        lambda: {"ledger": _ledger(held=0.5)},
    ),
    (
        "STATE",
        "fill price not decimal",
        lambda: {"evidence": _evidence(fills=(_fill(account_currency_price=10.0),))},
    ),
    (
        "STATE",
        "fills disagree with quantity change",
        lambda: {"evidence": _evidence(post_quantity=D(3))},
    ),
    (
        "STATE",
        "fills disagree with commissions",
        lambda: {"evidence": _evidence(fills=(_fill(commission=D(2)),))},
    ),
    (
        "STATE",
        "decimal overflow in fills",
        lambda: {
            "evidence": _evidence(
                fills=(_fill(signed_quantity=D("1E+999999999")),),
                unit_open=D("1E+999999999"),
            )
        },
    ),
]


@pytest.mark.parametrize(
    "code,case,build",
    _REFUSALS,
    ids=[f"{code}-{case}" for code, case, _ in _REFUSALS],
)
def test_damaged_native_evidence_is_refused_with_its_category(
    code: str, case: str, build: Callable[[], dict[str, object]]
) -> None:
    with pytest.raises(StateRefused) as caught:
        _run(**build())
    assert caught.value.reason == code
