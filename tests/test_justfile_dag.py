"""The justfile's dependency graph: `all` computes, collects and renders; `figures` only renders."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEADER = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*)((?: [^:\n]*)?):(?!=)\s*(.*)$")


def _recipes() -> dict[str, dict[str, object]]:
    """``{name: {"deps": [...], "body": [...]}}`` of every recipe in the justfile."""
    recipes: dict[str, dict[str, object]] = {}
    current = None
    for line in (ROOT / "justfile").read_text(encoding="utf-8").splitlines():
        if line.startswith(("#", "set ")) or not line.strip():
            continue
        if line.startswith((" ", "\t")):
            if current is not None:
                recipes[current]["body"].append(line.strip())
            continue
        match = HEADER.match(line)
        if match is None:
            current = None  # an assignment such as ``python := ...``
            continue
        name, _, dependencies = match.groups()
        deps = [
            token.strip("()").split()[0]
            for token in re.findall(r"\([^)]*\)|\S+", dependencies)
            if token.strip("()")
        ]
        recipes[name] = {"deps": deps, "body": []}
        current = name
    return recipes


def _reaches(recipes: dict, start: str, target: str) -> bool:
    seen: set[str] = set()
    stack = [start]
    while stack:
        name = stack.pop()
        if name == target:
            return True
        if name in seen or name not in recipes:
            continue
        seen.add(name)
        stack.extend(recipes[name]["deps"])
    return False


def _order(recipes: dict, start: str) -> list[str]:
    """The order just runs the recipes of ``start`` in: dependencies first, once each."""
    done: list[str] = []

    def visit(name: str) -> None:
        if name in done or name not in recipes:
            return
        for dependency in recipes[name]["deps"]:
            visit(dependency)
        done.append(name)

    visit(start)
    return done


def test_figures_only_renders_from_processed_data() -> None:
    figures = _recipes()["figures"]
    assert figures["deps"] == ["check-manifest"]
    body = " ".join(figures["body"])
    for forbidden in ("compute", "all", "bootstrap-smoothed-tree", "sequence-growth-rates"):
        assert not re.search(rf"\b{forbidden}\b", body.replace("just_executable()", "")), forbidden
    assert figures["body"][0].endswith("processed-restore")
    assert any("build figures" in line for line in figures["body"])
    assert any(line.endswith("name-outputs") for line in figures["body"])
    assert any(line.endswith("landscape-summary-table") for line in figures["body"])


def test_figures_builds_main_tables_1_and_2_before_naming() -> None:
    """The namer reads the flat Table 1 and 2 stems, so their builders run before it."""
    body = [line.split()[-1] for line in _recipes()["figures"]["body"]]
    for recipe in ("graph-descriptive-statistics", "candidate-band-comparison-table"):
        assert recipe in body
        assert body.index(recipe) < body.index("name-outputs")


def test_no_recipe_is_named_hpc() -> None:
    names = _recipes()
    assert not [name for name in names if "hpc" in name]
    for removed in ("bootstrap-restore", "migrate-outputs", "preflight"):
        assert removed not in names


def test_all_is_compute_then_manifest_then_figures() -> None:
    assert _recipes()["all"]["deps"] == ["compute", "processed-manifest", "figures"]


def test_all_reaches_the_papkou_download_before_any_stage() -> None:
    recipes = _recipes()
    assert _reaches(recipes, "all", "fetch-papkou2023")
    order = _order(recipes, "compute")
    for earlier, later in (
        ("fetch-papkou2023", "make-raw"),
        ("make-raw", "barseqfit-export"),
        ("barseqfit-export", "sequence-growth-rates"),
        ("sequence-growth-rates", "functional-classification"),
        ("functional-classification", "classification-probability-scans"),
        ("classification-probability-scans", "landscape-products"),
        ("landscape-products", "leaves-product"),
        ("bootstrap-draws", "leaves-product"),
        ("leaves-product", "tree-layout-products"),
        ("tree-layout-products", "tables"),
    ):
        assert order.index(earlier) < order.index(later), (earlier, later)


def test_the_stage_chain_has_every_stage_of_the_design() -> None:
    recipes = _recipes()
    for stage in (
        "comparison-analysis",
        "four-graph-comparisons",
        "landscape-products",
        "bootstrap-draws",
        "bootstrap-band-quantile-scan-product",
        "leaves-product",
        "tree-layout-products",
        "landscape-summary-product",
        "ridges-product",
        "ridge-entropy-product",
        "merge-flow-product",
        "peak-panels-product",
        "pooled-scatter-product",
        "threshold-diagnostics-product",
        "codon-entropy-analysis",
        "bootstrap-codon-entropy-product",
        "graph-tree-persistence-product",
        "candidate-edge-analysis",
        "component-analysis",
        "leading-saddle-band",
        "graph-descriptive-statistics",
        "tables",
    ):
        assert _reaches(recipes, "compute", stage), stage
    assert not _reaches(recipes, "figures", "compute")


def test_the_manifest_is_written_after_the_collect_and_checked_before_rendering() -> None:
    recipes = _recipes()
    # The collect is a body step, not a dependency: just runs a dependency once, so a dependency
    # already run by `tables` would skip the collect of the registry and tables written after it.
    body = recipes["processed-manifest"]["body"]
    assert recipes["processed-manifest"]["deps"] == []
    assert body[0].endswith("processed-collect")
    assert body[-1].endswith("processed write")
    assert any(line.endswith("processed check") for line in recipes["check-manifest"]["body"])
    assert any(line.endswith("check-manifest") for line in recipes["fetch-data"]["body"])


def test_both_by_bootstraps_and_scans_are_stages() -> None:
    recipes = _recipes()
    assert recipes["bootstrap-draws"]["deps"] == [
        "bootstrap-smoothed-tree",
        "bootstrap-smoothed-tree-by",
    ]
    assert recipes["bootstrap-band-scans"]["deps"] == [
        "bootstrap-band-quantile-scan",
        "bootstrap-band-quantile-scan-by",
    ]
    assert recipes["bootstrap-band-quantile-scan-product"]["deps"] == ["bootstrap-band-scans"]


def test_barseq_export_runs_export_papkou_in_the_barseqfit_checkout() -> None:
    body = " ".join(_recipes()["barseqfit-export"]["body"])
    assert "just export-papkou" in body and "barseqfit" in body
    text = (ROOT / "justfile").read_text(encoding="utf-8")
    assert "export BARSEQFIT_EXPORT" in text


@pytest.mark.parametrize("recipe", ["leaves-product", "landscape-products", "sequence-growth-rates"])
def test_stages_that_later_stages_read_from_processed_collect_first(recipe: str) -> None:
    assert any(line.endswith("processed-collect") for line in _recipes()[recipe]["body"])


def test_dotenv_is_loaded_before_the_exports() -> None:
    lines = (ROOT / "justfile").read_text(encoding="utf-8").splitlines()
    load = lines.index("set dotenv-load")
    export = next(i for i, line in enumerate(lines) if line.startswith("export "))
    assert load < export
    # the barseqfit folder is a fallback only, never a hard default over .env
    assert 'env("BARSEQFIT_EXPORT", "")' in "\n".join(lines)


def test_env_example_names_both_variables() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "BARSEQFIT_EXPORT=" in text and "PAPKOU2023RUGGED_DATA=" in text


def test_four_graph_comparisons_need_the_selection() -> None:
    assert "selection" in _recipes()["four-graph-comparisons"]["deps"]


def test_a_variant_bootstrap_has_its_own_growth_rate_checkpoint_first() -> None:
    """Each output root keeps its own growth-rate checkpoint; the variant bootstrap reads its root's."""
    recipes = _recipes()
    assert "sequence-growth-rates-by" in recipes["bootstrap-smoothed-tree-by"]["deps"]
    body = " ".join(recipes["sequence-growth-rates-by"]["body"])
    assert "DUBANEVICS2026TOPOLOGICAL_OUTPUT_ROOT=output/variants/{{variant}}" in body
    assert "DUBANEVICS2026TOPOLOGICAL_ANALYSIS_VARIANT={{variant}}" in body
    assert body.endswith("build sequence-growth-rates")


def test_tables_collect_products_after_the_last_product_stage() -> None:
    """The table recipes read data/processed/, so the collect runs after landscape-summary-product."""
    recipes = _recipes()
    deps = recipes["tables"]["deps"]
    assert "processed-collect" in deps
    assert deps.index("processed-collect") > deps.index("landscape-summary-product")
    order = _order(recipes, "all")
    assert order.index("landscape-summary-product") < order.index("tables")
    assert order.index("tables") < order.index("processed-manifest") < order.index("figures")


def _export_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str) -> str:
    """The BARSEQFIT_SCRATCH that ``just barseqfit-export`` hands to a stub barseqfit checkout."""
    import shutil
    import subprocess

    if shutil.which("just") is None:
        pytest.skip("just is not installed")
    stub = tmp_path / "barseqfit"
    stub.mkdir(exist_ok=True)
    (stub / "justfile").write_text(
        'export-papkou:\n    @printf "%s" "$BARSEQFIT_SCRATCH" > "$OUT"\n', encoding="utf-8"
    )
    out = tmp_path / "out.txt"
    dotenv = tmp_path / "empty.env"  # not this checkout's own .env
    dotenv.write_text("", encoding="utf-8")
    for name in ("BARSEQFIT_EXPORT", "BARSEQFIT_SCRATCH", "BARSEQFIT", "PAPKOU2023_BARSEQ_EXPORT"):
        monkeypatch.delenv(name, raising=False)
    environment = {**os.environ, "BARSEQFIT": str(stub), "OUT": str(out), **env}
    subprocess.run(
        ["just", "--dotenv-path", str(dotenv), "--justfile", str(ROOT / "justfile"), "--working-directory", str(ROOT), "barseqfit-export"],
        check=True,
        env=environment,
        capture_output=True,
    )
    return out.read_text(encoding="utf-8")


def test_barseqfit_export_passes_the_folder_this_repo_reads(tmp_path, monkeypatch) -> None:
    stub = str(tmp_path / "barseqfit")
    assert _export_target(tmp_path, monkeypatch) == f"{stub}/.scratch/papkou2023"
    assert _export_target(tmp_path, monkeypatch, BARSEQFIT_SCRATCH="/abs/s") == "/abs/s"
    assert _export_target(tmp_path, monkeypatch, BARSEQFIT_EXPORT="/abs/exp") == "/abs/exp"
    assert _export_target(tmp_path, monkeypatch, BARSEQFIT_EXPORT="rel/exp") == f"{ROOT}/rel/exp"
    awkward = "/a b/$x'q`z"
    assert _export_target(tmp_path, monkeypatch, BARSEQFIT_EXPORT=awkward) == awkward


def test_the_justfile_guard_ignores_an_empty_retired_name(tmp_path, monkeypatch) -> None:
    import shutil
    import subprocess

    if shutil.which("just") is None:
        pytest.skip("just is not installed")
    dotenv = tmp_path / "empty.env"
    dotenv.write_text("", encoding="utf-8")
    command = ["just", "--dotenv-path", str(dotenv), "--justfile", str(ROOT / "justfile"),
               "--working-directory", str(ROOT), "--dry-run", "barseqfit-export"]
    monkeypatch.setenv("PAPKOU2023_BARSEQ_EXPORT", "")
    assert subprocess.run(command, capture_output=True).returncode == 0
    monkeypatch.setenv("PAPKOU2023_BARSEQ_EXPORT", "/x")
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_peak_pair_distances_is_a_compute_step_after_the_bootstraps() -> None:
    recipes = _recipes()
    order = _order(recipes, "compute")
    assert "peak-pair-distances" in order
    assert order.index("bootstrap-draws") < order.index("peak-pair-distances")
    assert order.index("peak-pair-distances") < order.index("tables")
    # collected by the same step as every other stage, then read by `figures` from data/processed
    assert _order(recipes, "all").index("peak-pair-distances") < _order(recipes, "all").index(
        "processed-manifest"
    )
    assert not _reaches(recipes, "figures", "peak-pair-distances")
    # the standalone recipe stays: it runs no other recipe
    assert recipes["peak-pair-distances"]["deps"] == []
    assert any("build peak-pair-distances" in line for line in recipes["peak-pair-distances"]["body"])
