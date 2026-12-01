"""Retired environment variable names fail fast instead of being ignored."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from dubanevics2026topological.analysis import barseq_inputs
from dubanevics2026topological.analysis.barseq_inputs import load_barseq_export
from dubanevics2026topological.build import cli
from dubanevics2026topological.results import RunContext
from dubanevics2026topological.retired_environment import (
    RetiredEnvironmentError,
    check_retired_environment,
    retired_names_in,
)

ROOT = Path(__file__).resolve().parents[1]


def test_clean_environment_passes() -> None:
    check_retired_environment({"PATH": "/bin", "BARSEQFIT_EXPORT": "/x", "OUTPUT": "o"})


def test_prefix_rule_names_the_replacement() -> None:
    found = retired_names_in(
        {"FITNESSTREE_N_JOBS": "2", "FITNESSTREE_REFERENCE_ROOT": "r"}
    )
    assert found == {
        "FITNESSTREE_N_JOBS": "DUBANEVICS2026TOPOLOGICAL_N_JOBS",
        "FITNESSTREE_REFERENCE_ROOT": "DUBANEVICS2026TOPOLOGICAL_REFERENCE_ROOT",
    }


def test_special_names() -> None:
    found = retired_names_in({"PAPKOU2023_BARSEQ_EXPORT": "/x", "FITNESSTREE_RUN": "r"})
    assert found == {
        "PAPKOU2023_BARSEQ_EXPORT": "BARSEQFIT_EXPORT",
        "FITNESSTREE_RUN": "DUBANEVICS2026TOPOLOGICAL_RUN_ID",
    }


def test_one_message_lists_every_old_name() -> None:
    env = {
        "FITNESSTREE_OUTPUT_ROOT": "o",
        "PAPKOU2023_BARSEQ_EXPORT": "/x",
        "PATH": "/bin",
    }
    with pytest.raises(RetiredEnvironmentError) as info:
        check_retired_environment(env)
    message = str(info.value)
    assert "FITNESSTREE_OUTPUT_ROOT -> DUBANEVICS2026TOPOLOGICAL_OUTPUT_ROOT" in message
    assert "PAPKOU2023_BARSEQ_EXPORT -> BARSEQFIT_EXPORT" in message
    assert "PATH" not in message


def test_default_source_is_the_process_environment(monkeypatch) -> None:
    monkeypatch.setenv("FITNESSTREE_N_JOBS", "2")
    with pytest.raises(RetiredEnvironmentError, match="FITNESSTREE_N_JOBS"):
        check_retired_environment()


def test_run_context_construction_fails(monkeypatch) -> None:
    with pytest.raises(RetiredEnvironmentError, match="FITNESSTREE_RAW_DIR"):
        RunContext(env={"FITNESSTREE_RAW_DIR": "x"})
    monkeypatch.setenv("FITNESSTREE_HOST", "h")
    with pytest.raises(RetiredEnvironmentError, match="FITNESSTREE_HOST"):
        RunContext()


def test_build_cli_main_exits_with_the_message(monkeypatch) -> None:
    monkeypatch.setenv("FITNESSTREE_ANALYSIS_VARIANT", "v")
    with pytest.raises(SystemExit) as info:
        cli.main(["--help"])
    assert "DUBANEVICS2026TOPOLOGICAL_ANALYSIS_VARIANT" in str(info.value)


def test_barseq_export_loader_rejects_the_old_name(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(barseq_inputs, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("PAPKOU2023_BARSEQ_EXPORT", str(tmp_path))
    settings = {
        "analysis": {
            "candidate_tree_contrast": {"barseq_export_env": "PAPKOU2023_BARSEQ_EXPORT"}
        }
    }
    with pytest.raises(RetiredEnvironmentError, match="BARSEQFIT_EXPORT"):
        load_barseq_export(settings)


def test_configured_old_name_reads_barseqfit_export(tmp_path, monkeypatch) -> None:
    """The config value stays the old name (it is fingerprinted); the variable read is new."""
    monkeypatch.setattr(barseq_inputs, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("PAPKOU2023_BARSEQ_EXPORT", raising=False)
    monkeypatch.setenv("BARSEQFIT_EXPORT", str(tmp_path / "absent"))
    settings = {
        "analysis": {
            "candidate_tree_contrast": {"barseq_export_env": "PAPKOU2023_BARSEQ_EXPORT"}
        }
    }
    with pytest.raises(ValueError, match="BARSEQFIT_EXPORT points to a missing"):
        load_barseq_export(settings)


@pytest.mark.parametrize(
    "module",
    [
        "dubanevics2026topological.threshold.classification_probability_scans",
        "dubanevics2026topological.analysis",
    ],
)
def test_entry_points_fail_in_a_fresh_process(module: str) -> None:
    code = f"import {module}"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(ROOT / "src"),
            "FITNESSTREE_OUTPUT_ROOT": "x",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "DUBANEVICS2026TOPOLOGICAL_OUTPUT_ROOT" in result.stderr


def test_rawdata_config_loader_fails(monkeypatch) -> None:
    from dubanevics2026topological.rawdata import files

    monkeypatch.setenv("FITNESSTREE_DATA_CONFIG", "x")
    with pytest.raises(RetiredEnvironmentError):
        files.load_config()


def test_shipped_config_value_is_unchanged() -> None:
    """barseq_export_env is fingerprinted; its value must keep the old name."""
    import tomllib

    config = tomllib.loads(
        (ROOT / "config" / "analysis.toml").read_text(encoding="utf-8")
    )
    for section in ("candidate_tree_contrast", "sequence_growth_rates"):
        assert config[section]["barseq_export_env"] == "PAPKOU2023_BARSEQ_EXPORT"


def test_empty_retired_values_are_ignored() -> None:
    env = {"PAPKOU2023_BARSEQ_EXPORT": "", "FITNESSTREE_N_JOBS": "", "FITNESSTREE_RUN": ""}
    assert retired_names_in(env) == {}
    check_retired_environment(env)
    assert retired_names_in({**env, "FITNESSTREE_N_JOBS": "2"}) == {
        "FITNESSTREE_N_JOBS": "DUBANEVICS2026TOPOLOGICAL_N_JOBS"
    }
