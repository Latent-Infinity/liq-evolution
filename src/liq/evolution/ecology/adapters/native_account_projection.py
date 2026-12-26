"""Immutable ecology observations derived only from an actual core portfolio."""

import math
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from liq.core import PortfolioState
from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import AccountState


@dataclass(frozen=True, slots=True)
class AccountPublication:
    owner_id: str
    instrument: str
    as_of: datetime


def projected(
    portfolio: PortfolioState, publication: AccountPublication, commissions: Decimal
) -> AccountState:
    """Project native Decimal authority without carry, matching or another charge."""
    position = portfolio.positions.get(publication.instrument)
    if portfolio.equity <= 0:
        raise StateRefused("STATE")
    exposure = (
        Decimal(0) if position is None else position.market_value / portfolio.equity
    )
    values = float(portfolio.equity), float(exposure), float(commissions)
    if not all(math.isfinite(value) for value in values):
        raise StateRefused("STATE")
    return AccountState(
        publication.owner_id,
        publication.as_of,
        values[0],
        MappingProxyType({publication.instrument: values[1]}),
        values[2],
    )
