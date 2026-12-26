"""Actual source admission loop with fresh owned facts, never financial serialization."""

import hashlib
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace

import pytest

CURRENT = {
    1: (
        "portfolio.py",
        "6f5195ae5cc742aac32f23aaf0b56609b678bdbe6cab207f3b0d85b50a6a04fd",
    ),
    2: (
        "position.py",
        "09e9570366f7920db03601a6b71f4cc07f0614d855d9bb50362ff5b7855ae7b4",
    ),
    4: ("fill.py", "5509cba7cb62ff59b747943a39db0f7d442b0a50db772f997020cef42e893a68"),
}
STALE = {
    1: "129df52d1d16d1316015e455e12f0026167c44af497aa76d10a1ad4b0fb4253f",
    2: "07832b008c35c23ecec43d212b93bdcb004790e5d0d9f306af627f55c25d76a7",
    4: "2c2db2f01fccd0a29484cebe4429ebc03ffa8aa5bbdcee35667afbadc3bf66cd",
}
BINARIES = {
    "/owned/python": "58407daa50bd14e880a51a364b9ff1ae8b07be19b083566a6bf14b7d4d2a04de",
    "/owned/decimal": "3608c6e81309ec8ae14d1ba8b480cbb65590ccecde7eaa04c34c62ce8641c0aa",
    "/owned/base/lib/libpython3.12.dylib": "8749b60fc043d1f57f4d4b7b9bb18f4dfb74eac37bad6224cfbe45685c8d9b95",
    "/owned/_json": "ef5f7cf8de31ceb2cfe02cce3b03a6e6269db68c2a5fa9bd3b5e6e584e8f9710",
    "/owned/msgspec._core": "07818f25153e88a71dca3390c1149b3e7cb149239954b68e7879b8a47eaea050",
    "/owned/pydantic_core._pydantic_core": "bf6805d855cd784bf6d81a7a27f297ce8289bdc740b2e7a0e05ed599aa4b26fe",
}


@pytest.fixture
def owned():
    from liq.evolution.ecology.adapters import native_account_capture as api

    sources = [
        f"/owned/source-{index}"
        for index in range(len(api.EXPECTED_SERIALIZER_SOURCE_SHA256))
    ]
    digests = (
        dict(zip(sources, api.EXPECTED_SERIALIZER_SOURCE_SHA256, strict=True))
        | BINARIES
    )
    calls, specs = (
        [],
        {
            name: SimpleNamespace(origin="/owned/" + name)
            for name in ("_json", "msgspec._core", "pydantic_core._pydantic_core")
        },
    )
    modules = {
        name: ModuleType(name) for name in ("msgspec", "pydantic", "pydantic_core")
    }
    for name, version in (
        ("msgspec", "0.22.0"),
        ("pydantic", "2.12.5"),
        ("pydantic_core", "2.41.5"),
    ):
        vars(modules[name])["__version__"] = version
    decimal_type = SimpleNamespace(__basicsize__=104)
    facts = dict(vars(api))
    facts.update(modules)
    facts.update(
        sys=SimpleNamespace(
            modules=dict(modules),
            base_prefix="/owned/base",
            implementation=SimpleNamespace(name="cpython"),
            version_info=(3, 12, 8),
            platform="darwin",
            executable="/owned/python",
        ),
        os=SimpleNamespace(name="posix"),
        struct=SimpleNamespace(calcsize=lambda _format: 8),
        Decimal=decimal_type,
        cdecimal=SimpleNamespace(Decimal=decimal_type, __file__="/owned/decimal"),
        decimal=SimpleNamespace(
            __libmpdec_version__="2.5.1", MAX_EMAX=999999999999999999
        ),
        find_spec=specs.get,
        serializer_source_files=lambda: tuple(sources),
    )

    def digest(path):
        calls.append(path)
        return digests[path]

    facts["_binary_sha256"] = digest
    # Same code object, isolated globals and no cache reset or live admitted-state mutation.
    original = api._admitted_runtime.__wrapped__
    assert isinstance(original, FunctionType)
    run = FunctionType(original.__code__, facts)
    return SimpleNamespace(
        api=api,
        sources=sources,
        digests=digests,
        calls=calls,
        specs=specs,
        modules=modules,
        facts=facts,
        run=run,
    )


def current_digest(index):
    name, expected = CURRENT[index]
    source = Path(__file__).resolve().parents[3] / "liq-core/src/liq/core" / name
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    assert actual == expected
    return actual


@pytest.mark.parametrize("index", [1, 2, 4])
def test_reviewed_current_source_identity_reaches_actual_loop_success(owned, index):
    owned.digests[owned.sources[index]] = current_digest(index)
    assert owned.run() is None
    assert owned.calls[-len(owned.sources) :] == owned.sources


def test_all_three_actual_reviewed_sources_pass_together(owned):
    for index in CURRENT:
        owned.digests[owned.sources[index]] = current_digest(index)
    assert owned.run() is None
    assert owned.calls == [*BINARIES, *owned.sources]


@pytest.mark.parametrize("index", [1, 2, 4])
@pytest.mark.parametrize("kind", ["stale", "replaced"])
def test_stale_or_replaced_source_refuses_at_its_original_ordered_position(
    owned, index, kind
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    owned.digests[owned.sources[index]] = STALE[index] if kind == "stale" else "0" * 64
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls == [*BINARIES, *owned.sources[: index + 1]]


@pytest.mark.parametrize("package", ["msgspec", "pydantic", "pydantic_core"])
@pytest.mark.parametrize("fault", ["missing", "type", "value", "alias", "receiver"])
def test_loaded_module_version_and_identity_refusal_still_precedes_all_reads(
    owned, package, fault
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    module = owned.modules[package]
    if fault == "missing":
        del module.__version__
    elif fault == "type":
        module.__version__ = 0
    elif fault == "value":
        module.__version__ = "foreign"
    elif fault == "alias":
        owned.facts["sys"].modules[package] = object()
    else:
        assert fault == "receiver"
        owned.facts[package] = object()
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert not owned.calls


@pytest.mark.parametrize("path", list(BINARIES))
def test_each_preserved_binary_mismatch_refuses_before_source_reads(owned, path):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    owned.digests[path] = "0" * 64
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls == list(BINARIES)[: list(BINARIES).index(path) + 1]


@pytest.mark.parametrize(
    "module", ["_json", "msgspec._core", "pydantic_core._pydantic_core"]
)
@pytest.mark.parametrize("fault", ["missing", "origin"])
def test_missing_binary_selection_or_origin_refuses_without_reading_it(
    owned, module, fault
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    owned.specs[module] = None if fault == "missing" else SimpleNamespace(origin=None)
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert not any(path.startswith("/owned/source-") for path in owned.calls)
    assert "/owned/" + module not in owned.calls


@pytest.mark.parametrize("fault", ["count", "order"])
def test_source_count_and_order_remain_mandatory(owned, fault):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    if fault == "count":
        owned.sources.pop()
    else:
        owned.sources[0], owned.sources[3] = owned.sources[3], owned.sources[0]
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls[: len(BINARIES)] == list(BINARIES)


@pytest.mark.parametrize(
    "target,attribute,value",
    [
        ("sys", "implementation", SimpleNamespace(name="foreign")),
        ("sys", "version_info", (3, 12, 9)),
        ("sys", "platform", "foreign"),
        ("os", "name", "foreign"),
        ("struct", "calcsize", lambda _format: 4),
        ("Decimal", "__basicsize__", 0),
        ("decimal", "__libmpdec_version__", "foreign"),
        ("decimal", "MAX_EMAX", 0),
        ("cdecimal", "Decimal", object()),
    ],
)
def test_preserved_runtime_abi_checks_refuse_before_all_reads(
    owned, target, attribute, value
):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    setattr(owned.facts[target], attribute, value)
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert not owned.calls


@pytest.mark.parametrize("prefix", [None, "", "relative"])
def test_invalid_base_prefix_refuses_before_all_reads(owned, prefix):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    owned.facts["sys"].base_prefix = prefix
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert not owned.calls


def test_missing_base_prefix_refuses_before_all_reads(owned):
    from liq.evolution.ecology.checkpoint_state import StateRefused

    del owned.facts["sys"].base_prefix
    with pytest.raises(StateRefused, match="PROVENANCE"):
        owned.run()
    assert not owned.calls


def test_isolated_admission_does_not_populate_or_reset_real_runtime_cache(owned):
    before = owned.api._admitted_runtime.cache_info()
    assert owned.run.__globals__ is not vars(owned.api)
    assert owned.run() is None
    assert owned.api._admitted_runtime.cache_info() == before


def test_reviewed_sdk_source_and_core_identities_pass_the_actual_ordered_loop(owned):
    selected = owned.api.serializer_source_files()
    source = (
        Path(__file__).resolve().parents[3]
        / "liq-sim/src/liq/sim/continuation_codec.py"
    )
    assert len(selected) == 29 and Path(selected[6]) == source
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == "d0d556add313c07c087719e75004a0ec736e197572d9df066e7a16fc31826477"
    for index in CURRENT:
        owned.digests[owned.sources[index]] = current_digest(index)
    owned.digests[owned.sources[6]] = digest
    assert owned.run() is None and owned.calls == [*BINARIES, *owned.sources]


@pytest.mark.parametrize("fault", ["stale", "replacement", "unreviewed"])
def test_unadmitted_sdk_identity_refuses_before_any_later_source(owned, fault):
    values = {
        "stale": "c718fbf21273b05bff5ad8452ee4686983e877df302b4f607fdc68142c0f54b8",
        "replacement": "0" * 64,
        "unreviewed": hashlib.sha256(b"owned unreviewed SDK source").hexdigest(),
    }
    owned.digests[owned.sources[6]] = values[fault]
    with pytest.raises(owned.api.StateRefused, match="PROVENANCE"):
        owned.run()
    assert owned.calls == [*BINARIES, *owned.sources[:7]]
