"""Primitive input bindings and exact transcript-byte reconstruction."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from liq.evolution.ecology.substrate_state import (
    BarRecord,
    DigestPrefix,
    FeatureSpec,
    SegmentBoundary,
    SubstrateBinding,
    SubstrateStateError,
)
from liq.evolution.ecology.types import UtcTimestamp

if TYPE_CHECKING:
    from collections.abc import Iterable

    from liq.evolution.ecology.substrate import FeatureSubstrate


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise SubstrateStateError(reason)


def _count(value: int) -> bool:
    return type(value) is int and value >= 0


def _sha(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _utc(value: UtcTimestamp) -> bool:
    return isinstance(value, datetime) and value.utcoffset() == timedelta(0)


def _record(record: BarRecord) -> None:
    _require(isinstance(record, BarRecord), "Expected a source BarRecord")
    _require(
        bool(record.instrument) and isinstance(record.instrument, str),
        "Invalid record instrument",
    )
    _require(
        _utc(record.period_start) and _utc(record.period_end),
        "Record clocks must be UTC",
    )
    _require(record.period_start < record.period_end, "Invalid record period")
    _require(
        all(
            v is None or (type(v) in (float, int) and math.isfinite(v))
            for v in (record.open, record.high, record.low, record.close, record.volume)
        ),
        "Nonfinite record value",
    )


def _binding(binding: SubstrateBinding) -> None:
    _require(isinstance(binding, SubstrateBinding), "Expected substrate binding")
    _require(
        all(
            _sha(v)
            for v in (
                binding.source_identity,
                binding.config_identity,
                binding.code_identity,
            )
        ),
        "Invalid source/config/code SHA256 identity",
    )
    _require(
        isinstance(binding.feature_schema_version, str)
        and bool(binding.feature_schema_version),
        "Missing feature vocabulary",
    )
    _require(
        _count(binding.maximum_lookback) and binding.maximum_lookback > 0,
        "Invalid maximum lookback",
    )
    _require(
        binding.window_carries_across_segments is True,
        "Checkpoint window must cross segments",
    )
    _require(
        type(binding.features) is tuple and bool(binding.features),
        "Missing feature specifications",
    )
    names: set[str] = set()
    for spec in binding.features:
        _require(isinstance(spec, FeatureSpec), "Invalid feature specification")
        _require(
            isinstance(spec.name, str) and bool(spec.name) and spec.name not in names,
            "Invalid/duplicate feature name",
        )
        names.add(spec.name)
        _require(
            _count(spec.lookback) and 0 < spec.lookback <= binding.maximum_lookback,
            "Invalid feature lookback",
        )
        _require(_count(spec.availability_lag), "Invalid feature lag")
        _require(
            isinstance(spec.computation_key, str) and bool(spec.computation_key),
            "Missing computation registry key",
        )
    if binding.segments is not None:
        _require(
            type(binding.segments) is tuple and bool(binding.segments),
            "Invalid segment schedule",
        )
        ids: set[str] = set()
        previous: UtcTimestamp | None = None
        for segment in binding.segments:
            _require(isinstance(segment, SegmentBoundary), "Invalid segment boundary")
            _require(
                _utc(segment.starts_at)
                and (previous is None or segment.starts_at > previous),
                "Unordered segment clocks",
            )
            _require(
                isinstance(segment.segment_id, str)
                and bool(segment.segment_id)
                and segment.segment_id not in ids,
                "Invalid/duplicate segment ID",
            )
            _require(
                segment.segment_role in ("train", "validate", "test"),
                "Invalid segment role",
            )
            ids.add(segment.segment_id)
            previous = segment.starts_at


def _prefix(prefix: DigestPrefix) -> None:
    _require(isinstance(prefix, DigestPrefix), "Expected digest prefix")
    _require(
        _count(prefix.records) and _count(prefix.canonical_bytes),
        "Invalid prefix counts",
    )
    _require(_sha(prefix.sha256), "Invalid digest SHA256")
    _require(
        (prefix.records == 0) == (prefix.canonical_bytes == 0)
        and prefix.records <= prefix.canonical_bytes,
        "Inconsistent prefix counts",
    )
    _require(
        prefix.records != 0 or prefix.sha256 == hashlib.sha256().hexdigest(),
        "Invalid zero digest",
    )


def _check_binding(builder: FeatureSubstrate, binding: SubstrateBinding) -> None:
    _binding(binding)
    _require(
        builder.feature_schema_version == binding.feature_schema_version
        and builder.features.maximum_lookback == binding.maximum_lookback
        and builder.window_carries_across_segments
        == binding.window_carries_across_segments
        and (None if builder.segments is None else builder.segments.boundaries)
        == binding.segments,
        "Declared substrate structure differs from binding",
    )
    _require(
        tuple(
            (d.name, d.lookback, d.availability_lag)
            for d in builder.features.declarations
        )
        == tuple((s.name, s.lookback, s.availability_lag) for s in binding.features),
        "Actual FeatureSet differs from binding",
    )


def _rehash_prefix(chunks: Iterable[bytes], prefix: DigestPrefix) -> hashlib._Hash:
    """Rebuild only ordinary SHA state; the coordinator validates record frames."""
    _prefix(prefix)
    digest = hashlib.sha256()
    total = 0
    for chunk in chunks:
        _require(
            type(chunk) is bytes and bool(chunk),
            "Transcript chunk must be nonempty bytes",
        )
        total += len(chunk)
        _require(total <= prefix.canonical_bytes, "Transcript exceeds selected prefix")
        digest.update(chunk)
    _require(
        total == prefix.canonical_bytes and digest.hexdigest() == prefix.sha256,
        "Transcript length or digest mismatch",
    )
    return digest
