"""Every way the CLI's config source can be unusable is refused with one stable code."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from liq.evolution.cli import main as cli
from liq.evolution.cli.main import main


def _failure(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
    code = main(args)
    captured = capsys.readouterr()
    assert captured.out == ""
    return code, json.loads(captured.err)


def _file(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_yaml_config_is_read_and_an_empty_one_means_defaults(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _file(tmp_path, "c.yaml", "population_size: 321\n")
    assert main(["--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["config"]["population_size"] == 321
    empty = _file(tmp_path, "e.yml", "")
    assert main(["--config", str(empty)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


@pytest.mark.parametrize(
    "name,text,code",
    [
        ("c.json", "[1]", "evo.cli.config_schema_violation"),
        ("c.json", "{", "evo.cli.config_parse_error"),
        ("c.yaml", "- 1\n", "evo.cli.config_schema_violation"),
        ("c.yaml", "a: [", "evo.cli.config_parse_error"),
        ("c.toml", "", "evo.cli.config_type_unsupported"),
    ],
)
def test_an_unusable_config_file_is_refused_with_its_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    text: str,
    code: str,
) -> None:
    exit_code, failure = _failure(
        ["--config", str(_file(tmp_path, name, text))], capsys
    )
    assert exit_code == 2
    assert failure["error_code"] == code
    assert failure["ok"] is False


def test_a_missing_config_file_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, failure = _failure(["--config", str(tmp_path / "absent.json")], capsys)
    assert (exit_code, failure["error_code"]) == (2, "evo.cli.config_missing")


def test_an_unreadable_config_file_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "dir.json"
    directory.mkdir()
    exit_code, failure = _failure(["--config", str(directory)], capsys)
    assert (exit_code, failure["error_code"]) == (2, "evo.cli.config_read_failed")


def test_yaml_without_its_parser_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    exit_code, failure = _failure(
        ["--config", str(_file(tmp_path, "c.yaml", "a: 1\n"))], capsys
    )
    assert (exit_code, failure["error_code"]) == (2, "evo.cli.config_yaml_dependency")


def test_a_bad_argument_is_refused_and_help_exits_cleanly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code, failure = _failure(["--population-size", "many"], capsys)
    assert (exit_code, failure["error_code"]) == (2, "evo.cli.argparse_error")
    assert main(["--help"]) == 0
    capsys.readouterr()


def test_an_invalid_config_value_is_refused_by_validation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code, failure = _failure(["--population-size", "-1"], capsys)
    assert (exit_code, failure["error_code"]) == (2, "evo.cli.config_validation_error")


def test_every_override_flag_reaches_the_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "--stage-a-min-candidates",
                "5",
                "--stage-b-min-candidates",
                "3",
                "--stage-b-candidate-budget",
                "7",
                "--backtest-top-n",
                "4",
                "--regime-hysteresis-margin",
                "0.05",
                "--regime-min-persistence",
                "3",
                "--regime-confidence-threshold",
                "0.6",
                "--regime-occupancy-threshold",
                "0.1",
            ]
        )
        == 0
    )
    config = json.loads(capsys.readouterr().out)["config"]
    assert config["run"]["stage_a_min_candidates"] == 5
    assert config["run"]["stage_b_min_candidates"] == 3
    assert config["fitness_stages"]["backtest_top_n"] == 4


def test_an_unexpected_failure_is_reported_as_one(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(namespace: object) -> object:
        raise RuntimeError("declared")

    monkeypatch.setattr(cli, "_build_config", broken)
    exit_code, failure = _failure([], capsys)
    assert (exit_code, failure["error_code"]) == (1, "evo.cli.unexpected_error")
    assert failure["context"] == {"exception": "RuntimeError"}


def test_the_remaining_override_flags_reach_the_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "--max-depth",
                "4",
                "--generations",
                "3",
                "--seed",
                "11",
                "--batch-size",
                "8",
                "--full-eval-interval",
                "2",
                "--stage-a-threshold",
                "0.4",
                "--stage-a-candidate-budget",
                "100",
                "--label-metric",
                "accuracy",
                "--label-top-k",
                "0.3",
                "--backtest-metric",
                "total_return",
                "--no-use-backtest",
            ]
        )
        == 0
    )
    config = json.loads(capsys.readouterr().out)["config"]
    assert (config["max_depth"], config["generations"], config["seed"]) == (4, 3, 11)
    assert (config["batch_size"], config["full_eval_interval"]) == (8, 2)
    assert config["run"]["stage_a_threshold"] == 0.4
    assert config["fitness_stages"]["label_metric"] == "accuracy"
    assert config["fitness_stages"]["use_backtest"] is False
    assert config["fitness"]["stage_b_enabled"] is False


def test_a_budget_above_the_guardrail_is_refused_unless_allowed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code, failure = _failure(["--stage-a-candidate-budget", "10000000"], capsys)
    assert (exit_code, failure["error_code"]) == (2, "evo.cli.unsafe_budget")
    assert main(["--stage-a-candidate-budget", "10000000", "--allow-expensive"]) == 0
    capsys.readouterr()
