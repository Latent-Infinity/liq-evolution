"""Decision origins and actual source points shared by account profiles."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import assert_never

from liq.evolution.ecology.checkpoint_state import StateRefused
from liq.evolution.ecology.types import Bar, PositionTarget


def counter(value: int) -> bool:
    """A local persisted counter is a strict, portable nonnegative integer."""
    return type(value) is int and 0 <= value < 2**63


@dataclass(frozen=True, slots=True)
class _OriginClock:
    decision_index: int
    as_of: datetime
    matures_at_index: int
    native_origin_index: int

    def __post_init__(self) -> None:
        if (
            not all(
                counter(value)
                for value in (
                    self.decision_index,
                    self.matures_at_index,
                    self.native_origin_index,
                )
            )
            or self.matures_at_index != self.decision_index + 1
            or self.as_of.tzinfo is None
            or self.as_of.utcoffset() != timedelta(0)
        ):
            raise StateRefused("PROVENANCE")


@dataclass(frozen=True, slots=True)
class LearnedOrigin(_OriginClock):
    agent_id: str
    learned_revision: int

    def __post_init__(self) -> None:
        _OriginClock.__post_init__(self)
        if not self.agent_id or not counter(self.learned_revision):
            raise StateRefused("PROVENANCE")


@dataclass(frozen=True, slots=True)
class BookOrigin(_OriginClock):
    book_id: str
    member_revisions: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        _OriginClock.__post_init__(self)
        identities = tuple(identity for identity, _ in self.member_revisions)
        if (
            not self.book_id
            or not identities
            or identities != tuple(sorted(set(identities)))
            or any(
                not identity or not counter(revision)
                for identity, revision in self.member_revisions
            )
        ):
            raise StateRefused("PROVENANCE")


@dataclass(frozen=True, slots=True)
class DepartureOrigin(_OriginClock):
    agent_id: str
    last_learned_revision: int

    def __post_init__(self) -> None:
        _OriginClock.__post_init__(self)
        if not self.agent_id or not counter(self.last_learned_revision):
            raise StateRefused("PROVENANCE")


type TargetOrigin = LearnedOrigin | BookOrigin | DepartureOrigin


@dataclass(frozen=True, slots=True)
class OriginTarget:
    target: PositionTarget
    origin: TargetOrigin

    def __post_init__(self) -> None:
        match self.origin:
            case LearnedOrigin(agent_id=owner) | DepartureOrigin(agent_id=owner):
                pass
            case BookOrigin(book_id=owner):
                pass
            case unreachable:
                assert_never(unreachable)
        if (
            (self.target.agent_id, self.target.as_of) != (owner, self.origin.as_of)
            or not self.target.instrument
            or not math.isfinite(self.target.target_exposure)
        ):
            raise StateRefused("PROVENANCE")


@dataclass(frozen=True, slots=True)
class WholeParent:
    """Use the production whole-parent matcher without engineering admissions."""


@dataclass(frozen=True, slots=True)
class FirstHalf:
    """Admit the first declared child of original parent zero.

    A strict command is mandatory for every account that receives it. With
    ``when_eligible`` it is advisory per account: an account that cannot slice
    its original parent takes the whole parent instead.
    """

    when_eligible: bool = False


@dataclass(frozen=True, slots=True)
class RemainingHalf:
    """Admit the same original parent's actual unexecuted residual.

    Strict is mandatory per account; with ``when_eligible`` an account that is
    not in the first-filled probe state takes the whole-parent path.
    """

    when_eligible: bool = False


@dataclass(frozen=True, slots=True)
class ActingPoint:
    bar: Bar
    decision_index: int
    native_bar_index: int
    next_period_start: datetime | None
    next_decision_as_of: datetime | None
    source_exhausted: bool
    source_binding: str
    fx_rates: Mapping[str, Decimal]
    admission: WholeParent | FirstHalf | RemainingHalf

    def __post_init__(self) -> None:
        absent = self.next_period_start is None and self.next_decision_as_of is None
        if (
            not counter(self.decision_index)
            or not counter(self.native_bar_index)
            or type(self.source_exhausted) is not bool
            or type(self.admission) not in (WholeParent, FirstHalf, RemainingHalf)
            or self.source_exhausted != absent
            or (self.next_period_start is None) != (self.next_decision_as_of is None)
        ):
            raise StateRefused("CLOCK")
        if (
            self.next_period_start is not None
            and self.next_decision_as_of is not None
            and (
                self.next_period_start.tzinfo is None
                or self.next_decision_as_of.tzinfo is None
                or self.next_period_start.utcoffset() != timedelta(0)
                or self.next_decision_as_of.utcoffset() != timedelta(0)
                or self.next_period_start < self.bar.period_end
                or self.next_decision_as_of <= self.next_period_start
            )
        ):
            raise StateRefused("CLOCK")
        object.__setattr__(self, "fx_rates", MappingProxyType(dict(self.fx_rates)))


def origin_identity(origin: TargetOrigin) -> tuple[str, tuple[tuple[str, int], ...]]:
    """Keep historical origin kind and actual learned revisions distinct."""
    match origin:
        case LearnedOrigin(agent_id=identity, learned_revision=revision):
            return "learned", ((identity, revision),)
        case BookOrigin(member_revisions=members):
            return "book", members
        case DepartureOrigin(agent_id=identity, last_learned_revision=revision):
            return "departure", ((identity, revision),)
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class ShownOrigin:
    """One actual post-normalization reading and its living learned-state revisions."""

    decision_index: int
    as_of: datetime
    matures_at_index: int
    member_revisions: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if (
            not counter(self.decision_index)
            or not counter(self.matures_at_index)
            or self.matures_at_index != self.decision_index + 1
            or type(self.as_of) is not datetime
            or self.as_of.tzinfo is None
            or self.as_of.utcoffset() != timedelta(0)
            or type(self.member_revisions) is not tuple
            or not self.member_revisions
        ):
            raise StateRefused("PROVENANCE")
        if any(
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not str
            or not pair[0]
            or not counter(pair[1])
            for pair in self.member_revisions
        ):
            raise StateRefused("PROVENANCE")
        identities = tuple(identity for identity, _ in self.member_revisions)
        if identities != tuple(sorted(set(identities))):
            raise StateRefused("PROVENANCE")


def rates_identity(rates: Mapping[str, Decimal]) -> str:
    """Bind the exact supplied map using the existing canonical decimal text."""
    text = {key: str(value) for key, value in rates.items()}
    return hashlib.sha256(
        json.dumps(text, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
