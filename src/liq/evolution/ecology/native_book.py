"""Independent native quantity/fill attribution within the existing book ledger."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import UUID

from .account_factory import AccountBar, BookExecutionFill, NativeBookExecution
from .account_origin import BookOrigin, ShownOrigin, counter
from .checkpoint_state import StateRefused
from .types import BOOK_ACCOUNT_ID, Bar

if TYPE_CHECKING:
    from .book_ledger import BookLedger


def gross(
    ledger: BookLedger, current: AccountBar, bar: Bar, *, tau_bar: float
) -> Decimal:
    """Admit one actual current native book record and derive gross without an equity residual."""
    evidence = current.native_execution
    account = current.observation
    if evidence is None or type(evidence) is not NativeBookExecution:
        raise StateRefused("PROFILE")
    if (
        evidence.owner_id != BOOK_ACCOUNT_ID
        or account.agent_id != BOOK_ACCOUNT_ID
        or evidence.instrument != ledger.instrument
        or bar.instrument != ledger.instrument
        or (evidence.period_start, evidence.period_end)
        != (bar.period_start, bar.period_end)
        or account.as_of != bar.period_end
        or set(account.exposures) != {ledger.instrument}
        or type(evidence.fills) is not tuple
        or not counter(evidence.decision_index)
        or not counter(evidence.native_bar_index)
    ):
        raise StateRefused("PROVENANCE")
    if any(
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
        for value in (
            evidence.source_content_hash,
            evidence.mapping_identity,
            evidence.fx_identity,
        )
    ):
        raise StateRefused("PROVENANCE")
    if any(
        type(stamp) is not datetime
        or stamp.tzinfo is None
        or stamp.utcoffset() != timedelta(0)
        for stamp in (evidence.period_start, evidence.period_end)
    ):
        raise StateRefused("CLOCK")
    scalars = (
        evidence.unit_open,
        evidence.unit_close,
        evidence.prior_quantity,
        evidence.post_quantity,
        evidence.opening_equity,
        evidence.closing_equity,
        evidence.commissions_before,
        evidence.commissions_after,
    )
    if any(type(value) is not Decimal or not value.is_finite() for value in scalars):
        raise StateRefused("STATE")
    if any(
        type(value) is not float or not math.isfinite(value)
        for value in (
            account.equity,
            account.costs_charged,
            account.exposures[ledger.instrument],
        )
    ):
        raise StateRefused("STATE")
    if (
        evidence.unit_open <= 0
        or account.equity != float(evidence.closing_equity)
        or account.costs_charged != float(evidence.commissions_after)
        or ledger.costs_charged != float(evidence.commissions_before)
    ):
        raise StateRefused("STATE")
    absent = (
        evidence.previous_native_index is None,
        evidence.previous_period_end is None,
        evidence.previous_unit_close is None,
    )
    if any(absent) != all(absent):
        raise StateRefused("CLOCK")
    gap = Decimal(0)
    if evidence.previous_unit_close is None:
        if (
            ledger.close is not None
            or ledger.held != 0
            or evidence.prior_quantity != 0
            or evidence.commissions_before != 0
            or float(evidence.opening_equity) != ledger.equity
        ):
            raise StateRefused("STATE")
    else:
        stamp, index = evidence.previous_period_end, evidence.previous_native_index
        if (
            stamp is None
            or index is None
            or not counter(index)
            or index + 1 != evidence.native_bar_index
            or type(stamp) is not datetime
            or stamp.tzinfo is None
            or stamp.utcoffset() != timedelta(0)
            or stamp > bar.period_start
        ):
            raise StateRefused("CLOCK")
        if (
            ledger.close is None
            or type(evidence.previous_unit_close) is not Decimal
            or not evidence.previous_unit_close.is_finite()
        ):
            raise StateRefused("STATE")
        try:
            gap = evidence.prior_quantity * (
                evidence.unit_open - evidence.previous_unit_close
            )
        except ArithmeticError:
            raise StateRefused("STATE") from None
    if not math.isfinite(ledger.equity) or not math.isfinite(tau_bar) or tau_bar <= 0:
        raise StateRefused("STATE")
    limit = tau_bar * max(1.0, ledger.equity)
    try:
        before = (
            Decimal(0)
            if evidence.previous_unit_close is None
            else evidence.prior_quantity * evidence.previous_unit_close
        )
        _joined(before, ledger.held * ledger.equity, limit)
        _joined(
            evidence.post_quantity * evidence.unit_close,
            account.exposures[ledger.instrument] * account.equity,
            limit,
        )
        _joined(evidence.opening_equity, ledger.equity + float(gap), limit)
    except ArithmeticError:
        raise StateRefused("STATE") from None
    ids: set[UUID] = set()
    quantity, commissions, fills_gross = Decimal(0), Decimal(0), Decimal(0)
    for fill in evidence.fills:
        if (
            type(fill) is not BookExecutionFill
            or type(fill.parent_origin) is not BookOrigin
        ):
            raise StateRefused("PROVENANCE")
        if (
            any(
                type(identity) is not UUID
                for identity in (
                    fill.parent_order_id,
                    fill.child_order_id,
                    fill.fill_id,
                )
            )
            or fill.fill_id in ids
            or fill.parent_origin.book_id != BOOK_ACCOUNT_ID
        ):
            raise StateRefused("PROVENANCE")
        origin = fill.parent_origin
        ShownOrigin(
            origin.decision_index,
            origin.as_of,
            origin.matures_at_index,
            origin.member_revisions,
        )
        if (
            not counter(origin.native_origin_index)
            or origin.native_origin_index >= evidence.native_bar_index
            or origin.matures_at_index > evidence.decision_index
            or origin.as_of > bar.period_start
            or any(
                identity == BOOK_ACCOUNT_ID for identity, _ in origin.member_revisions
            )
        ):
            raise StateRefused("PROVENANCE")
        if any(
            type(value) is not Decimal or not value.is_finite()
            for value in (
                fill.signed_quantity,
                fill.account_currency_price,
                fill.commission,
            )
        ):
            raise StateRefused("STATE")
        ids.add(fill.fill_id)
        try:
            quantity += fill.signed_quantity
            commissions += fill.commission
            fills_gross += fill.signed_quantity * (
                evidence.unit_open - fill.account_currency_price
            )
        except ArithmeticError:
            raise StateRefused("STATE") from None
    try:
        if (
            evidence.post_quantity != evidence.prior_quantity + quantity
            or evidence.commissions_after != evidence.commissions_before + commissions
        ):
            raise StateRefused("STATE")
        result = (
            gap
            + evidence.post_quantity * (evidence.unit_close - evidence.unit_open)
            + fills_gross
        )
    except ArithmeticError:
        raise StateRefused("STATE") from None
    if not result.is_finite():
        raise StateRefused("STATE")
    return result


def _joined(actual: Decimal, expected: float, limit: float) -> None:
    """Use the book's unchanged tolerance for cross-derived finite USD notionals."""
    value = float(actual)
    if (
        not math.isfinite(value)
        or not math.isfinite(expected)
        or abs(value - expected) > limit
    ):
        raise StateRefused("STATE")
