"""Named encoding stages for one actual native/local state under the admitted ABI."""

from __future__ import annotations

import _decimal as cdecimal
import decimal
import hashlib
import os
import struct
import sys
from collections.abc import Mapping
from decimal import Decimal
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Final

import msgspec
import pydantic
import pydantic_core

from liq.evolution.ecology.account_snapshot_capture import SnapshotEncodingBound
from liq.evolution.ecology.adapters import native_account_state as st
from liq.evolution.ecology.adapters.native_account_capture_measure import (
    measure,
    serializer_source_files,
)
from liq.evolution.ecology.adapters.native_account_capture_shape import check_hint
from liq.evolution.ecology.adapters.native_account_capture_size import _join
from liq.evolution.ecology.checkpoint_state import StateRefused

_HEADER_PROFILE: Final = (
    "f4109ee5d84baf7dc35de51fdb59170a25c969aec566e262f905d523977ef872",
    "cba044c76b6bc3ae6cfa49df1121cad7552140157b9e61e11cbb6580cc5d74cf",
    "ea0b9c6b296c13aed6ecaa50b463e39a9c1bdc059b84f50507fd8247b2e660f9",
)


EXPECTED_SERIALIZER_SOURCE_SHA256: Final = (
    # BaseModel.model_dump
    "5994f1c16f358a097be58d34cc72499a8537a82352cbed4a084984b013dfb624",
    # core.PortfolioState.serialize_orders
    "6f5195ae5cc742aac32f23aaf0b56609b678bdbe6cab207f3b0d85b50a6a04fd",
    # core.Position.serialize_decimal
    "09e9570366f7920db03601a6b71f4cc07f0614d855d9bb50362ff5b7855ae7b4",
    # core.OrderRequest.serialize_decimal
    "5070de25d6bcebe5dd12dda8a6b713f82ee41179ee01b0cd944f1513689ea900",
    # core.Fill.serialize_decimal
    "5509cba7cb62ff59b747943a39db0f7d442b0a50db772f997020cef42e893a68",
    # st._decimal_schema
    "694680c2361ad8d6c652a10c221c9d2cc116184eb0444fae6eb57f2fbf81760f",
    # native_codec._encode_model
    "d0d556add313c07c087719e75004a0ec736e197572d9df066e7a16fc31826477",
    # nc._configuration_fingerprint
    "157885d5ea7c383e36035c6b496d73069ebbcf0fc77631fb4fd2d0f3e11101ce",
    # native_validation._validate
    "efe02b07e975e17a4076c4a58be00a12e6f4d6b19619a2aee3f7b16df48b5a0f",
    # native_orders._order_graph
    "babdf47c1873199938c1fae1db5af116754d97c60bdedaf14c783afa8db97135",
    # origin.origin_identity
    "efe4fbd350ec4059fbb3d9ba3fc86435a79d8d15f94d97f15521dd85105f2f64",
    # parent_identity
    "80e1084485684df325da9fe64aa699721e7249d766f3d0a3b754523c885d9c6d",
    # validate_native_account
    "7e9c608f40ea5b26ad11162fd3bf043e9d73f4c31b99006c9803583f8c2eb714",
    # json.dumps
    "d5d41e2c29049515d295d81a6d40b4890fbec8d8482cfb401630f8ef2f77e4d5",
    # json.JSONEncoder.iterencode
    "af7bd40a0d0d0a3e726a9b4b3a2a543019f6ab97a340d0162a9c29ca9da97869",
    # Path.__str__
    "10ba48ae8063cfe7589436041d0d4628c05f427c7709cf8e75e486f8930cc32c",
    # uuid5
    "fe357bff7241e9fd6f86ee81567fd20aeec2e17460428ea9b7924bebf57301fc",
    # ns
    "9eb5acffbd38a210d77e8aa1d87b96133af7ba67f6889703b1cd945ed79fb192",
    # checkpoint
    "0afc96ff4a0f760158af87701cb40131c80fcf85bac533676311d5a45e5876fb",
    # accounting
    "e94d4d815a2c2039467f7f0c51679080531642f52b1c9a90aa4e42223c7f4590",
    # brackets
    "444a4421b6e099505ace16e8c25c3a7e23449a1e551c32990bbf26ecfaa7f466",
    # simulator
    "deaf40d17940a2d231b7cce76997cd16676763f988ada876c54fb31665de945d",
    # config
    "eff13ea3dfbcfb555ecbbdd78167699b1ae9a0a4d830d2a75a71662e1f79dcac",
    # factory
    "d0a2b6f06adcd0db4d357741a4ef28b1211585ffaff5daa9d1b4f2868c90ddab",
    # ecology
    "dffa939fb55d5d265282e8bb4e7c3cea379ce32442e6c13ccfd94efa50d9c1e8",
    # core_enums
    "e3358d11325726d62c40a65993d4f4bdf06ca286203cb7b23bf0d022c719c49c",
    # native_execution
    "fadfdfddb55976399f585016b4268e9fd3b469cb96b301e5e941b7dacedc8fb7",
    # nc._configuration_projection (shared configuration serialization)
    "aa9806d788013cd635cc3c741eed8a7d6a69af9d13d263e2219dfeb9422cb9e2",
    "0e50dee5699999112139e3752be6491a4f0253142c7f977618bdff677a555aae",
)


def _binary_sha256(path: str) -> str:
    # Once-per-runtime software admission, not data-dependent encoding work.
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            while chunk := stream.read(8192):
                digest.update(chunk)
    except OSError:
        raise StateRefused("PROVENANCE") from None
    return digest.hexdigest()


@cache
def _admitted_runtime() -> None:
    for name, module, expected in (
        ("msgspec", msgspec, "0.22.0"),
        ("pydantic", pydantic, "2.12.5"),
        ("pydantic_core", pydantic_core, "2.41.5"),
    ):
        if (
            type(module) is not ModuleType
            or sys.modules.get(name) is not module
            or type(actual := vars(module).get("__version__")) is not str
            or actual != expected
        ):
            raise StateRefused("PROVENANCE")
    base_prefix = vars(sys).get("base_prefix")
    if type(base_prefix) is not str or not base_prefix.startswith("/"):
        raise StateRefused("PROVENANCE")
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:3] != (3, 12, 8)
        or os.name != "posix"
        or sys.platform != "darwin"
        or struct.calcsize("P") != 8
        or Decimal is not cdecimal.Decimal
        or Decimal.__basicsize__ != 104
        or decimal.__libmpdec_version__ != "2.5.1"
        or decimal.MAX_EMAX != 999999999999999999
        or _binary_sha256(sys.executable)
        != "58407daa50bd14e880a51a364b9ff1ae8b07be19b083566a6bf14b7d4d2a04de"
        or _binary_sha256(cdecimal.__file__)
        != "3608c6e81309ec8ae14d1ba8b480cbb65590ccecde7eaa04c34c62ce8641c0aa"
    ):
        raise StateRefused("PROVENANCE")
    if (
        _binary_sha256(str(Path(base_prefix) / "lib" / "libpython3.12.dylib"))
        != "8749b60fc043d1f57f4d4b7b9bb18f4dfb74eac37bad6224cfbe45685c8d9b95"
    ):
        raise StateRefused("PROVENANCE")
    for module, expected in (
        ("_json", "ef5f7cf8de31ceb2cfe02cce3b03a6e6269db68c2a5fa9bd3b5e6e584e8f9710"),
        (
            "msgspec._core",
            "07818f25153e88a71dca3390c1149b3e7cb149239954b68e7879b8a47eaea050",
        ),
        (
            "pydantic_core._pydantic_core",
            "bf6805d855cd784bf6d81a7a27f297ce8289bdc740b2e7a0e05ed599aa4b26fe",
        ),
    ):
        spec = find_spec(module)
        if (
            spec is None
            or spec.origin is None
            or _binary_sha256(spec.origin) != expected
        ):
            raise StateRefused("PROVENANCE")

    sources = serializer_source_files()
    if len(sources) != len(EXPECTED_SERIALIZER_SOURCE_SHA256):
        raise StateRefused("PROVENANCE")
    for path, expected in zip(sources, EXPECTED_SERIALIZER_SOURCE_SHA256, strict=True):
        if _binary_sha256(path) != expected:
            raise StateRefused("PROVENANCE")


def _stdlib_json_work(characters: int) -> int:
    # CPython's POSIX ASCII writer can retain old/new1.25x capacity plus one escaped chunk.
    capacity = characters + characters // 4
    return 2 * (capacity + 1) + characters + 1


def _hash_work(characters: int) -> int:
    # The prior SHA256 hex result can remain alive while the next digest is evaluated.
    return 65 + max(_stdlib_json_work(characters), 65)


def _msgpack_capacity(payload: int) -> int:
    # The native1.5x double growth involves integer→double and multiplication rounding.
    rounding = 1 << max(0, payload.bit_length() - 51)
    return max(32, (3 * payload + 1) // 2 + rounding)


def _uuid_name_work(characters: int) -> int:
    return max(
        _stdlib_json_work(characters),
        (characters + 1) + (characters + 1) + (characters + 17) + 17,
        (characters + 1) + 21 + 17,
    )


def _identity_work(state: st.NativeEcologyAccountState) -> int:
    context = state.native.context
    maximum = 0
    for index, link in enumerate(state.links):
        origin = link.origin_target.origin
        kind, pairs = st.origin_identity(origin)
        name = (
            "ecology-native-parent-v1",
            context.run_id,
            context.owner_id,
            origin.decision_index,
            kind,
            pairs,
            index,
        )
        maximum = max(maximum, measure(name, "local", frozenset()).ascii_json)
    for allocated in state.native.identity_allocations:
        name = (context.run_id, context.owner_id, allocated.counter, allocated.purpose)
        maximum = max(maximum, measure(name, "local", frozenset()).ascii_json)
    return 0 if not maximum else _uuid_name_work(maximum)


def native_encoding_bound(
    state: st.NativeEcologyAccountState,
    *,
    fx_rates: Mapping[str, Decimal] | None,
) -> SnapshotEncodingBound:
    """Pre-count actual declared values, with actual runtime FX for outer validation.

    None represents encoding without the outer rate-dependent account validator.
    The actual account capture path must supply its bound map, including explicit{}.
    This is a logical serialized-copy/owned-buffer credit, not a physical-RAM claim.
    """
    if type(state) is not st.NativeEcologyAccountState:
        raise StateRefused("STATE")
    _admitted_runtime()
    try:
        native = measure(state.native, "native", frozenset())
        metadata = measure(state, "local", frozenset())
        provider = measure(
            state.native.native_checkpoint.provider_config, "json", frozenset()
        )
        config = measure(
            state.native.native_checkpoint.simulator_config, "json", frozenset()
        )
        context = measure(state.native.context, "local", frozenset())
        if fx_rates is not None:
            check_hint(Mapping[str, Decimal], fx_rates)
        rates = None if fx_rates is None else measure(fx_rates, "local", frozenset())
        identity = _identity_work(state)
        if (
            state.schema_version,
            state.native.schema_version,
            state.native.native_checkpoint.schema_version,
        ) != (2, 1, 2):
            raise StateRefused("PROFILE")
    except (RecursionError, NameError, TypeError):
        raise StateRefused("STATE") from None
    p = native.packed
    # Fixed envelope's45 ASCII characters include native_payload quotes, excluding its2Phex.
    payload = 2 * p + metadata.utf8 + 45
    native_capacity = _msgpack_capacity(p)
    json_capacity = max(1024, 2 * payload)
    json_resize = 1024 if payload <= 1024 else payload + json_capacity
    projections = provider.string_storage + config.string_storage
    canonical_projection = max(provider.string_storage, config.string_storage)
    q = max(provider.ascii_json, config.ascii_json)
    fingerprint = _join((provider, config, context)).ascii_json
    config_work = max(
        projections
        + canonical_projection
        + max(provider.scalar_peak, config.scalar_peak)
        + _hash_work(q),
        projections + context.scalar_peak + _hash_work(fingerprint),
    )
    request_work = (
        2 * native.request_storage
        + native.scalar_peak
        + _hash_work(native.request_ascii)
    )
    rate_work = (
        130
        if rates is None
        else rates.string_storage + rates.scalar_peak + _hash_work(rates.ascii_json)
    )
    caches = (
        native.cache_bytes
        + metadata.cache_bytes
        + (0 if rates is None else rates.cache_bytes)
    )
    work = caches + max(
        config_work,
        request_work,
        rate_work,
        identity,
        2 * (native_capacity + 1)
        + native.sort_peak
        + native.hook_peak
        + native.scalar_peak,
        native_capacity + 1 + 2 * p + 1,
        2 * p + 1 + max(json_resize, json_capacity + metadata.scalar_peak),
    )
    random_state = state.native.native_checkpoint.random_state
    version = random_state[0] if random_state else None
    return SnapshotEncodingBound(
        state.owner_id,
        work,
        payload,
        version if type(version) is int and version in (2, 3) else None,
    )
