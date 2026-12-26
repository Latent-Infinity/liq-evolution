"""Ephemeral serialization credit without provider or storage dependencies."""

from __future__ import annotations

import sys
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Final, Protocol

from .checkpoint_state import StateRefused

_PORTABLE_BYTES: Final = min(sys.maxsize, (1 << 63) - 1)


@dataclass(frozen=True, slots=True, repr=False)
class SnapshotEncodingBound:
    """An admitted owner's transient work and retained-payload allowances."""

    owner_id: str
    working_bytes: int
    payload_bytes: int
    rng_state_version: int | None = None

    def __post_init__(self) -> None:
        if type(self.owner_id) is not str or not self.owner_id:
            raise StateRefused("OWNER")
        if (
            type(self.working_bytes) is not int
            or type(self.payload_bytes) is not int
            or not 0 <= self.working_bytes <= _PORTABLE_BYTES
            or not 0 < self.payload_bytes <= _PORTABLE_BYTES
            or self.working_bytes + self.payload_bytes > _PORTABLE_BYTES
        ):
            raise StateRefused("STATE")
        if self.rng_state_version is not None and (
            type(self.rng_state_version) is not int
            or self.rng_state_version not in (2, 3)
        ):
            raise StateRefused("STATE")


class SnapshotEncodingCredit(Protocol):
    """Transfer actual immutable output from its already-paid payload allowance."""

    def retain(self, payload: bytes) -> None: ...


class AccountSnapshotCapture(Protocol):
    """Own scoped encoding credit and outer-lived retained bytes, never native state."""

    def encoding(
        self, bound: SnapshotEncodingBound
    ) -> AbstractContextManager[SnapshotEncodingCredit]: ...
