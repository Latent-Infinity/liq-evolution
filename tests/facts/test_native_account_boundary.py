"""Exact native adapter paths hold execution providers without leaking them inward."""

from pathlib import Path

import pytest

from tests.support import boundary_scan

NATIVE_PATHS = (
    "adapters/native_account.py",
    "adapters/native_account_state.py",
    "adapters/native_account_codec.py",
    "adapters/native_account_bindings.py",
    "adapters/native_account_execution.py",
    "adapters/native_account_validation.py",
    "adapters/native_account_orders.py",
    "adapters/native_account_factory.py",
    "adapters/native_account_evidence.py",
    "adapters/native_account_capture_measure.py",
)


def _source(tmp_path: Path, relative: str, text: str) -> tuple[Path, Path]:
    """Create import metadata only; none of these neutral modules is executed."""
    src = tmp_path / "src"
    root = src / "liq/evolution/ecology"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return src, root


@pytest.mark.parametrize("relative", ("adapters/liq_sim.py", *NATIVE_PATHS))
def test_only_the_exact_execution_adapter_unit_holds_native_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative: str,
) -> None:
    # Given: a neutral direct provider import at one explicitly approved path.
    _, root = _source(
        tmp_path, relative, "from liq.sim.continuation import SimulatorSession\n"
    )
    monkeypatch.setattr(boundary_scan, "ECOLOGY_ROOT", root)

    # When: the real scanner inspects the unexecuted module.
    violations = boundary_scan.execution_model_imports_outside_the_execution_adapter()

    # Then: the exact cohesive adapter unit is admitted, including the legacy adapter.
    assert violations == []


@pytest.mark.parametrize(
    "relative", ("decision.py", "adapters/native_account_extra.py")
)
def test_core_and_lookalike_adapters_still_refuse_direct_native_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative: str,
) -> None:
    # Given: the same neutral import outside the exact permitted paths.
    _, root = _source(
        tmp_path, relative, "from liq.sim.continuation import SimulatorSession\n"
    )
    monkeypatch.setattr(boundary_scan, "ECOLOGY_ROOT", root)

    # When: the real direct-import guard is applied.
    violations = boundary_scan.execution_model_imports_outside_the_execution_adapter()

    # Then: neither core access nor a prefix lookalike is permitted.
    assert violations == [f"{relative} imports liq.sim.continuation"]


@pytest.mark.parametrize("source", ("decision.py", "adapters/native_account_extra.py"))
@pytest.mark.parametrize("held", NATIVE_PATHS)
def test_provider_paths_are_followed_when_reached_from_core_or_unlisted_adapters(
    tmp_path: Path,
    source: str,
    held: str,
) -> None:
    # Given: a listed native unit holds the provider and an unlisted source reaches it.
    src, root = _source(
        tmp_path, held, "from liq.sim.continuation import SimulatorSession\n"
    )
    module = held.removesuffix(".py").replace("/", ".")
    _source(tmp_path, source, f"import liq.evolution.ecology.{module}\n")

    # When: the unchanged real transitive scanner follows that dependency.
    violations = boundary_scan.ecology_transitive_reach(ecology_root=root, src_root=src)

    # Then: excluding a provider holder as a source never stops traversal through it.
    source_module = source.removesuffix(".py").replace("/", ".")
    assert any(
        violation.startswith(f"liq.evolution.ecology.{source_module} reaches liq.sim")
        and f"liq.evolution.ecology.{module}" in violation
        for violation in violations
    )


def test_capture_main_reaches_sdk_only_through_the_measure_holder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the actual two-module relationship as unexecuted import metadata.
    src, root = _source(
        tmp_path,
        "adapters/native_account_capture.py",
        "from .native_account_capture_measure import measure\n",
    )
    _source(
        tmp_path,
        "adapters/native_account_capture_measure.py",
        "from liq.sim.continuation import SimulatorSession\n",
    )
    monkeypatch.setattr(boundary_scan, "ECOLOGY_ROOT", root)

    # When: both real guards inspect the same known relationship.
    direct = boundary_scan.execution_model_imports_outside_the_execution_adapter()
    transitive = boundary_scan.ecology_transitive_reach(root, src)

    # Then: main stays a global source but has this SDK-only membership.
    assert root / "adapters/native_account_capture.py" in (
        boundary_scan.ecology_reach_sources(root)
    )
    assert direct == []
    assert transitive == []


def test_capture_main_still_refuses_a_direct_sdk_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a direct SDK import in main, which is not a direct provider holder.
    _, root = _source(
        tmp_path,
        "adapters/native_account_capture.py",
        "from liq.sim.continuation import SimulatorSession\n",
    )
    monkeypatch.setattr(boundary_scan, "ECOLOGY_ROOT", root)

    # When: the unchanged direct guard scans the unexecuted module.
    violations = boundary_scan.execution_model_imports_outside_the_execution_adapter()

    # Then: transitive membership never grants a direct import.
    assert violations == [
        "adapters/native_account_capture.py imports liq.sim.continuation"
    ]


@pytest.mark.parametrize(
    "source", ("decision.py", "adapters/native_account_capture_extra.py")
)
def test_capture_main_is_still_followed_from_core_and_lookalike_adapters(
    tmp_path: Path,
    source: str,
) -> None:
    # Given: an unlisted module reaches the known main-to-measure chain.
    src, root = _source(
        tmp_path,
        "adapters/native_account_capture.py",
        "from .native_account_capture_measure import measure\n",
    )
    _source(
        tmp_path,
        "adapters/native_account_capture_measure.py",
        "from liq.sim.continuation import SimulatorSession\n",
    )
    _source(
        tmp_path,
        source,
        "import liq.evolution.ecology.adapters.native_account_capture\n",
    )

    # When: the real closure traverses main and measure from the unlisted source.
    violations = boundary_scan.ecology_transitive_reach(root, src)

    # Then: excluding the known SDK start never cuts a traversed dependency.
    source_module = source.removesuffix(".py").replace("/", ".")
    assert any(
        violation.startswith(f"liq.evolution.ecology.{source_module} reaches liq.sim")
        and "adapters.native_account_capture ->" in violation
        and "adapters.native_account_capture_measure ->" in violation
        for violation in violations
    )


@pytest.mark.parametrize(
    "forbidden",
    (
        "liq.gp.evolution",
        "liq.evolution.fitness.behavior_descriptors",
        "liq.evolution.qd.orchestrator",
    ),
)
def test_capture_main_still_refuses_other_providers_through_measure(
    tmp_path: Path,
    forbidden: str,
) -> None:
    # Given: the permitted SDK relationship is changed to another provider.
    src, root = _source(
        tmp_path,
        "adapters/native_account_capture.py",
        "from .native_account_capture_measure import measure\n",
    )
    _source(
        tmp_path, "adapters/native_account_capture_measure.py", f"import {forbidden}\n"
    )

    # When: the same full-scope real guard follows the known holder.
    violations = boundary_scan.ecology_transitive_reach(root, src)

    # Then: main retains the GP, descriptor and QD prohibitions.
    assert any(
        violation.startswith(
            f"liq.evolution.ecology.adapters.native_account_capture reaches {forbidden}"
        )
        for violation in violations
    )
