"""UUID scratch admission uses its source-derived bound without formatting values."""

from typing import Never
from uuid import UUID

import pytest


@pytest.fixture
def sizes(monkeypatch: pytest.MonkeyPatch):
    from liq.evolution.ecology.adapters import native_account_capture_size

    def forbidden_format(_value: UUID) -> Never:
        raise AssertionError("UUID formatting must not run during scalar measurement")

    monkeypatch.setattr(UUID, "__str__", forbidden_format)
    return native_account_capture_size


@pytest.mark.parametrize("mode", ["native", "json", "python", "local"])
@pytest.mark.parametrize("bits", [0, (1 << 128) - 1], ids=["zero", "maximum"])
def test_uuid_reserves_full_writer_peak_without_formatting(sizes, mode, bits):
    # Given an exact nonfinancial identity and the selected source-derived writer cut.
    value = UUID(int=bits)
    minimum_live_cut = 33 + 37 + 115
    complete_peak = minimum_live_cut + 37

    # When the actual scalar branch measures the borrowed value.
    result = sizes._scalar(value, mode)

    # Then all existing size axes stay intact and the complete current cut is paid.
    assert result.scalar_peak >= minimum_live_cut
    assert result.scalar_peak == complete_peak
    assert (result.packed, result.utf8, result.characters, result.ascii_json) == (
        41,
        38,
        38,
        38,
    )
    assert (result.cache_bytes, result.hook_peak, result.request_storage) == (0, 0, 0)


@pytest.mark.parametrize("mode", ["native", "json", "python", "local"])
def test_join_propagates_uuid_peak_with_unchanged_borrowed_peer(sizes, mode):
    # Given a UUID scalar and an unrelated nonfinancial null scalar.
    identity = sizes._scalar(UUID(int=0), mode)
    peer = sizes._scalar(None, mode)

    # When the real shared join combines the existing scalar measurements.
    result = sizes._join((peer, identity))

    # Then the new peak survives and the peer's original axes are unaffected.
    assert result.scalar_peak == 222
    assert (
        peer.packed,
        peer.utf8,
        peer.characters,
        peer.ascii_json,
        peer.scalar_peak,
    ) == (
        1,
        4,
        4,
        4,
        0,
    )


@pytest.mark.parametrize("mode", ["native", "json", "python", "local"])
def test_join_preserves_existing_larger_unicode_current_work(sizes, mode):
    # Given a nonfinancial Unicode scalar whose existing UTF8 work exceeds UUID work.
    peer = sizes._scalar("漢" * 1024, mode)
    identity = sizes._scalar(UUID(int=0), mode)
    assert peer.scalar_peak > 222

    # When the shared join combines both measurements.
    result = sizes._join((identity, peer))

    # Then increasing the UUID row cannot replace a larger existing scalar peak.
    assert result.scalar_peak == peer.scalar_peak
