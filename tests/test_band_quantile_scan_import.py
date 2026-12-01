"""Importing a band-quantile scan folder made on another machine."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from dubanevics2026topological.analysis import (
    bootstrap_band_quantile_scan as scan_module,
)
from dubanevics2026topological.analysis.band_quantile_scan_import import (
    STATES,
    ScanImportError,
    import_band_quantile_scan,
    main,
)
from dubanevics2026topological.analysis.band_quantile_scan_panels import (
    PANELS,
    load_grid,
)
from dubanevics2026topological.simplification import checkpoint_identity

PERSISTENCE = [0.2, 0.5, 0.9]
SEED = 20261019  # [bootstrap_smoothed_tree] seed of config/analysis.toml


@pytest.fixture(autouse=True)
def _isolated_roots(tmp_path_factory, monkeypatch) -> None:
    """Keep every test off the checkout's ``output/`` and ``data/processed/``.

    The importer's guard reads the run context's output root when a test passes none;
    an empty tmp root stands in for it (tests that need their own set both variables).
    """
    base = tmp_path_factory.mktemp("roots")
    monkeypatch.setenv("DUBANEVICS2026TOPOLOGICAL_OUTPUT_ROOT", str(base / "output"))
    monkeypatch.setenv("DUBANEVICS2026TOPOLOGICAL_PROCESSED_ROOT", str(base / "processed"))


def _source(
    directory: Path,
    *,
    legacy: bool,
    state: str = "published",
    scan: pl.DataFrame | None = None,
    checkpoint: dict | None = None,
    record: bool = True,
) -> Path:
    directory.mkdir(parents=True)
    scan = scan if scan is not None else pl.DataFrame(
        {"q": [0.0, 0.5, 0.95, 1.0], "c": [0.05, 0.1, 0.2, 0.4], "surviving_peaks": [3, 2, 1, 0]}
    )
    names = scan_module.LEGACY_FILES if legacy else (scan_module.SCAN_FILE, scan_module.SURVIVAL_FILE)
    scan.write_parquet(directory / names[0])
    scan_module.survival_curve(PERSISTENCE).write_parquet(directory / names[1])
    if record:
        panel = next(p for p in PANELS if p.state == state)
        (directory / "provenance.json").write_text(
            json.dumps(
                {
                    "graph": panel.as_dict(),
                    "config": {
                        "checkpoint": checkpoint
                        or {"band_quantile": 0.95, "n_replicates": 10000, "seed": SEED}
                    },
                    "artifacts": {
                        name: checkpoint_identity.sha256_of(directory / name) for name in names
                    },
                }
            ),
            encoding="utf-8",
        )
    return directory


@pytest.mark.parametrize("legacy", [True, False])
def test_either_layout_is_written_under_the_new_names(tmp_path: Path, legacy: bool) -> None:
    source = _source(tmp_path / "src", legacy=legacy)
    imported = import_band_quantile_scan("published", source, processed_root=tmp_path / "processed")
    assert (imported.draws, imported.seed, imported.band_quantile) == (10000, SEED, 0.95)
    assert f"10,000 bootstrap draws, seed {SEED}, band quantile 0.95" in imported.describe()
    target = tmp_path / "processed" / "band_quantile_scan" / "published"
    assert sorted(p.name for p in target.iterdir()) == [
        "peaks_by_band_quantile.parquet",
        "peaks_by_threshold.parquet",
        "provenance.json",
    ]
    record = json.loads((target / "provenance.json").read_text(encoding="utf-8"))
    assert record["artifacts"] == {
        name: checkpoint_identity.sha256_of(target / name)
        for name in (scan_module.SCAN_FILE, scan_module.SURVIVAL_FILE)
    }


def test_an_imported_state_is_a_panel_the_grid_reads_with_its_draw_count(tmp_path: Path) -> None:
    root = tmp_path / "processed"
    for state in ("published_by", "reflected_by", "published", "reflected"):
        _source_dir = _source(tmp_path / state, legacy=True, state=state)
        import_band_quantile_scan(state, _source_dir, processed_root=root)
    panels = load_grid(root)
    assert [p["panel"].state for p in panels] == ["published", "published_by", "reflected", "reflected_by"]
    assert panels[0]["summary_settings"]["n_replicates"] == 10000


def test_an_existing_target_is_overwritten_and_old_names_are_removed(tmp_path: Path) -> None:
    root = tmp_path / "processed"
    target = root / "band_quantile_scan" / "reflected"
    target.mkdir(parents=True)
    for name in scan_module.LEGACY_FILES:
        (target / name).write_bytes(b"old")
    import_band_quantile_scan(
        "reflected", _source(tmp_path / "src", legacy=True, state="reflected"), processed_root=root
    )
    assert not any((target / name).exists() for name in scan_module.LEGACY_FILES)


@pytest.mark.parametrize("state", ["full", "published_band", "default", "../x"])
def test_states_outside_the_four_panels_are_refused(tmp_path: Path, state: str) -> None:
    source = _source(tmp_path / "src", legacy=True)
    with pytest.raises(ScanImportError, match="Unknown state"):
        import_band_quantile_scan(state, source, processed_root=tmp_path / "processed")
    assert not (tmp_path / "processed").exists()
    assert set(STATES) == {"published", "published_by", "reflected", "reflected_by"}


def test_a_missing_table_or_provenance_is_refused(tmp_path: Path) -> None:
    source = _source(tmp_path / "a", legacy=True)
    (source / "survival.parquet").unlink()
    with pytest.raises(ScanImportError, match="both tables"):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")
    source = _source(tmp_path / "b", legacy=True, record=False)
    with pytest.raises(ScanImportError, match="provenance"):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")


@pytest.mark.parametrize(
    ("scan", "message"),
    [
        (pl.DataFrame({"q": [0.0, 1.0], "c": [0.1, 0.2]}), "columns"),
        (
            pl.DataFrame({"q": [0.0, 0.5], "c": [0.1, 0.2], "surviving_peaks": [3, 2]}),
            "from 0 to 1",
        ),
        (
            pl.DataFrame({"q": [0.0, 0.95, 1.0], "c": [0.3, 0.2, 0.4], "surviving_peaks": [3, 2, 0]}),
            "non-decreasing",
        ),
    ],
)
def test_an_invalid_scan_is_refused(tmp_path: Path, scan: pl.DataFrame, message: str) -> None:
    source = _source(tmp_path / "src", legacy=True, scan=scan)
    with pytest.raises(ScanImportError, match=message):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")
    assert not (tmp_path / "p").exists()


def test_a_provenance_of_another_graph_or_off_grid_quantile_is_refused(tmp_path: Path) -> None:
    source = _source(tmp_path / "a", legacy=True, state="reflected")
    with pytest.raises(ScanImportError, match="graph"):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")
    off_grid = pl.DataFrame(
        {"q": [0.0, 0.5, 0.9, 1.0], "c": [0.05, 0.1, 0.2, 0.4], "surviving_peaks": [3, 2, 1, 0]}
    )
    source = _source(tmp_path / "b", legacy=True, scan=off_grid)
    with pytest.raises(ScanImportError, match="grid"):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")


def _rewrite_graph(source: Path, **changes) -> None:
    path = source / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["graph"] = {**record["graph"], **changes}
    path.write_text(json.dumps(record), encoding="utf-8")


def test_an_earlier_variant_name_is_imported_and_reported(tmp_path: Path, capsys) -> None:
    source = _source(tmp_path / "src", legacy=True)
    _rewrite_graph(source, variant="point_papkou_original")
    imported = import_band_quantile_scan("published", source, processed_root=tmp_path / "p")
    assert "recorded under the earlier variant name 'point_papkou_original'" in imported.describe()
    record = json.loads((imported.target / "provenance.json").read_text(encoding="utf-8"))
    assert record["graph"]["variant"] == "point_papkou_original"


def test_a_provenance_without_a_graph_is_imported_and_says_so(tmp_path: Path) -> None:
    source = _source(tmp_path / "src", legacy=True)
    path = source / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["graph"]
    path.write_text(json.dumps(record), encoding="utf-8")
    imported = import_band_quantile_scan("published", source, processed_root=tmp_path / "p")
    assert "could not be confirmed" in imported.describe()


@pytest.mark.parametrize("changes", [{"threshold": "candidate"}, {"fdr": "by"}])
def test_a_wrong_threshold_or_fdr_is_refused_even_under_an_earlier_name(
    tmp_path: Path, changes: dict
) -> None:
    source = _source(tmp_path / "src", legacy=True)
    _rewrite_graph(source, variant="point_papkou_original", **changes)
    with pytest.raises(ScanImportError, match="graph"):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")


def test_a_damaged_table_is_refused(tmp_path: Path) -> None:
    source = _source(tmp_path / "src", legacy=True)
    with (source / "scan.parquet").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises((ScanImportError, pl.exceptions.PolarsError)):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")


def test_the_command_reports_and_refuses(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DUBANEVICS2026TOPOLOGICAL_PROCESSED_ROOT", str(tmp_path / "processed"))
    monkeypatch.setenv("DUBANEVICS2026TOPOLOGICAL_OUTPUT_ROOT", str(tmp_path / "output"))
    source = _source(tmp_path / "src", legacy=True)
    assert main(["published", str(source)]) == 0
    assert f"10,000 bootstrap draws, seed {SEED}, band quantile 0.95" in capsys.readouterr().out
    assert main(["nowhere", str(source)]) == 1
    assert "Unknown state" in capsys.readouterr().err
    assert (tmp_path / "processed" / "band_quantile_scan" / "published").is_dir()


def test_collect_removes_old_named_tables_beside_the_new_product(tmp_path: Path) -> None:
    from dubanevics2026topological.results import RunContext, processed

    output = tmp_path / "output"
    product = output / "bootstrap_band_quantile_scan" / "label"
    product.mkdir(parents=True)
    (product / "manifest.json").write_text(
        json.dumps({"scientific_identity": {}, "created_at": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    for name in (scan_module.SCAN_FILE, scan_module.SURVIVAL_FILE, "metadata.json"):
        (product / name).write_bytes(b"new")
    root = tmp_path / "processed"
    target = root / "band_quantile_scan" / "reflected_by"
    target.mkdir(parents=True)
    for name in scan_module.LEGACY_FILES:
        (target / name).write_bytes(b"old")
    context = RunContext(output_root=output, processed_root=root, raw_data_dir=tmp_path / "raw")
    processed.collect(context)
    assert sorted(p.name for p in target.iterdir()) == [
        "manifest.json",
        "metadata.json",
        "peaks_by_band_quantile.parquet",
        "peaks_by_threshold.parquet",
    ]


def test_legacy_files_are_kept_unless_both_new_tables_exist(tmp_path: Path) -> None:
    for name in scan_module.LEGACY_FILES:
        (tmp_path / name).write_bytes(b"old")
    (tmp_path / scan_module.SCAN_FILE).write_bytes(b"new")
    assert scan_module.remove_legacy_files(tmp_path) == []
    assert all((tmp_path / name).exists() for name in scan_module.LEGACY_FILES)
    (tmp_path / scan_module.SURVIVAL_FILE).write_bytes(b"new")
    assert len(scan_module.remove_legacy_files(tmp_path)) == 2


def test_collect_skips_an_old_layout_scan_product(tmp_path: Path) -> None:
    from dubanevics2026topological.results import RunContext, processed

    output = tmp_path / "output"
    product = output / "bootstrap_band_quantile_scan" / "label"
    product.mkdir(parents=True)
    (product / "manifest.json").write_text(
        json.dumps({"scientific_identity": {}, "created_at": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    for name in (*scan_module.LEGACY_FILES, "metadata.json"):
        (product / name).write_bytes(b"old")
    root = tmp_path / "processed"
    context = RunContext(output_root=output, processed_root=root, raw_data_dir=tmp_path / "raw")
    with pytest.warns(UserWarning, match="bootstrap-band-scans"):
        processed.collect(context)
    assert not (root / "band_quantile_scan").exists() or not any(
        (root / "band_quantile_scan").rglob("*.parquet")
    )


def _local_product(output: Path, state_root: str = "") -> None:
    product = output / state_root / "bootstrap_band_quantile_scan" / "label"
    product.mkdir(parents=True)
    (product / "manifest.json").write_text(
        json.dumps({"scientific_identity": {}, "created_at": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )


@pytest.mark.parametrize("state", ["published_by", "reflected_by"])
def test_an_fdr_state_is_refused_while_a_local_scan_product_exists(
    tmp_path: Path, state: str
) -> None:
    output = tmp_path / "output"
    _local_product(output, "" if state == "reflected_by" else f"variants/threshold=published_fdr=by_q=0.05")
    source = _source(tmp_path / "src", legacy=False, state=state)
    with pytest.raises(ScanImportError, match="local product wins"):
        import_band_quantile_scan(
            state, source, processed_root=tmp_path / "p", output_root=output
        )
    assert not (tmp_path / "p").exists()
    # The non-FDR states and a state with no local product import as before.
    other = "published" if state == "published_by" else "reflected"
    import_band_quantile_scan(
        other,
        _source(tmp_path / "other", legacy=False, state=other),
        processed_root=tmp_path / "p",
        output_root=output,
    )


def test_the_default_processed_root_follows_the_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUBANEVICS2026TOPOLOGICAL_PROCESSED_ROOT", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("DUBANEVICS2026TOPOLOGICAL_OUTPUT_ROOT", str(tmp_path / "output"))
    imported = import_band_quantile_scan("published", _source(tmp_path / "src", legacy=False))
    assert imported.target == tmp_path / "elsewhere" / "band_quantile_scan" / "published"
    assert imported.target.is_dir()


@pytest.mark.parametrize("field", ["artifacts", "config", "checkpoint"])
def test_a_non_object_record_part_is_a_scan_import_error(tmp_path: Path, field: str) -> None:
    source = _source(tmp_path / "src", legacy=False)
    path = source / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if field == "checkpoint":
        record["config"]["checkpoint"] = [1]
    else:
        record[field] = ["x"]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ScanImportError):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")


@pytest.mark.parametrize(
    ("change", "label"),
    [
        ({"n_replicates": 500}, "draws"),
        ({"seed": 7}, "seed"),
        ({"band_quantile": 0.5}, "band quantile"),
    ],
)
def test_other_draws_seed_or_band_quantile_is_refused(tmp_path: Path, change, label) -> None:
    checkpoint = {"band_quantile": 0.95, "n_replicates": 10000, "seed": SEED, **change}
    source = _source(tmp_path / "src", legacy=False, checkpoint=checkpoint)
    with pytest.raises(ScanImportError, match=label):
        import_band_quantile_scan("published", source, processed_root=tmp_path / "p")
    assert not (tmp_path / "p").exists()


def _without_graph(source: Path) -> None:
    path = source / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["graph"]
    path.write_text(json.dumps(record), encoding="utf-8")


def test_a_graphless_scan_is_compared_with_the_tree_peak_count(tmp_path: Path) -> None:
    root = tmp_path / "p"
    pairs = root / "tree" / "published" / "persistence_pairs.parquet"
    pairs.parent.mkdir(parents=True)
    source = _source(tmp_path / "src", legacy=False)
    _without_graph(source)
    pl.DataFrame({"persistence": PERSISTENCE}).write_parquet(pairs)
    imported = import_band_quantile_scan("published", source, processed_root=root)
    assert "confirmed against the tree" in imported.describe()
    pl.DataFrame({"persistence": PERSISTENCE + [1.0]}).write_parquet(pairs)
    with pytest.raises(ScanImportError, match="another graph"):
        import_band_quantile_scan("published", source, processed_root=root)
    pairs.unlink()
    pairs.parent.rmdir()
    assert "could not be confirmed" in import_band_quantile_scan(
        "published", source, processed_root=root
    ).describe()


def test_a_failure_midway_leaves_the_target_untouched(tmp_path: Path, monkeypatch) -> None:
    import shutil

    root = tmp_path / "p"
    target = root / "band_quantile_scan" / "published"
    import_band_quantile_scan("published", _source(tmp_path / "a", legacy=False), processed_root=root)
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    real = shutil.copyfile
    calls = []

    def flaky(src, dst, **kwargs):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", flaky)
    with pytest.raises(OSError, match="disk full"):
        import_band_quantile_scan("published", _source(tmp_path / "b", legacy=False), processed_root=root)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before
    assert [p.name for p in target.parent.iterdir()] == ["published"]


def test_importing_a_folder_onto_itself_converts_the_old_names(tmp_path: Path) -> None:
    root = tmp_path / "p"
    folder = _source(root / "band_quantile_scan" / "published", legacy=True)
    import_band_quantile_scan("published", folder, processed_root=root)
    assert sorted(p.name for p in folder.iterdir()) == [
        "peaks_by_band_quantile.parquet",
        "peaks_by_threshold.parquet",
        "provenance.json",
    ]
