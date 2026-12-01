"""Import a band-quantile scan folder made elsewhere into ``data/processed/band_quantile_scan/<state>/``.

A scan folder holds the two tables (``peaks_by_band_quantile.parquet`` with ``q``, ``c``,
``surviving_peaks`` and ``peaks_by_threshold.parquet`` with ``tau``, ``surviving_peaks``)
and ``provenance.json``. The source may use the names of either layout (the two tables
were called ``scan.parquet`` and ``survival.parquet`` before). Nothing is recomputed: the
source is validated, then its tables are copied byte for byte under the current names
together with its provenance (the table names in the provenance's hash record are renamed
to match). Only the four states of ``PANELS`` are accepted. The import is meant for the two
non-FDR states (``published``, ``reflected``); the two FDR states (``published_by``,
``reflected_by``) are produced by their scan recipes, and an import of one is refused while a
local scan product for it exists in ``output/`` (``just processed-manifest`` would merge the
two into a mixed folder). The recorded draw count, seed and band quantile must equal
``[bootstrap_smoothed_tree]`` in ``config/analysis.toml``; the three files are written to a
sibling folder that then replaces the target.

Run ``python -m dubanevics2026topological.analysis.band_quantile_scan_import <state> <source-dir>``
(``just import-band-quantile-scan``). ``MANIFEST.tsv`` is not updated; run
``just processed-manifest`` afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from ..results.context import REPO_ROOT, RunContext
from ..simplification import checkpoint_identity
from .band_quantile_scan_panels import PANELS, SCAN_DIR_NAME, ScanPanel
from .bootstrap_band_quantile_scan import (
    LEGACY_SCAN_FILE,
    LEGACY_SURVIVAL_FILE,
    RECORD_NAME,
    SCAN_COLUMNS,
    SCAN_FILE,
    SURVIVAL_COLUMNS,
    SURVIVAL_FILE,
)

STATES = tuple(panel.state for panel in PANELS)
# Current name first, then the name of the earlier layout.
_NAMES = {SCAN_FILE: (SCAN_FILE, LEGACY_SCAN_FILE), SURVIVAL_FILE: (SURVIVAL_FILE, LEGACY_SURVIVAL_FILE)}


class ScanImportError(ValueError):
    """The source folder is not a valid band-quantile scan for the state."""


def _graph_mismatch(graph: Any, panel: ScanPanel) -> bool:
    """True when a recorded graph is not the panel's (threshold, fdr and, if both record one, q).

    The variant name is not compared: scans made before the variants were renamed record
    the earlier spelling of the same graph.
    """
    if not isinstance(graph, dict):
        return True
    expected = panel.as_dict()
    if any(graph.get(key) != expected[key] for key in ("threshold", "fdr")):
        return True
    return "q" in graph and "q" in expected and graph["q"] != expected["q"]


@dataclass(frozen=True)
class ImportedScan:
    """What was imported and where it was written."""

    state: str
    target: Path
    draws: int | None
    seed: int | None
    band_quantile: float
    note: str | None = None

    def describe(self) -> str:
        draws = "unknown" if self.draws is None else f"{self.draws:,}"
        seed = "unknown" if self.seed is None else str(self.seed)
        text = (
            f"Imported band-quantile scan {self.state}: {draws} bootstrap draws, seed {seed}, "
            f"band quantile {self.band_quantile:g} -> {self.target}"
        )
        return text if self.note is None else f"{text}\n{self.note}"


def _panel(state: str) -> ScanPanel:
    for panel in PANELS:
        if panel.state == state:
            return panel
    raise ScanImportError(
        f"Unknown state {state!r}: the band-quantile scan states are {', '.join(STATES)}."
    )


def _source_table(source: Path, current: str) -> Path:
    for name in _NAMES[current]:
        if (source / name).is_file():
            return source / name
    raise ScanImportError(
        f"{source} has no {current} (nor {_NAMES[current][1]}); a scan folder needs both tables."
    )


def _read(path: Path, columns: tuple[str, ...]) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    if set(frame.columns) != set(columns) or len(frame.columns) != len(columns):
        raise ScanImportError(
            f"{path.name} has columns {frame.columns}, expected {list(columns)}."
        )
    frame = frame.select(*columns)
    for column in columns:
        values = frame[column]
        if values.null_count() or (values.dtype.is_float() and not values.is_finite().all()):
            raise ScanImportError(f"{path.name} column {column!r} has missing or non-finite values.")
    return frame


def _check_scan(scan: pl.DataFrame) -> None:
    if scan.height < 2:
        raise ScanImportError("The scan table needs at least two rows (q = 0 and q = 1).")
    q = scan["q"].to_numpy()
    c = scan["c"].to_numpy()
    counts = scan["surviving_peaks"].to_numpy()
    if not math.isclose(q[0], 0.0, abs_tol=1e-12) or not math.isclose(q[-1], 1.0, abs_tol=1e-12):
        raise ScanImportError(f"The q grid must run from 0 to 1, not {q[0]:g} to {q[-1]:g}.")
    if not (q[1:] > q[:-1]).all():
        raise ScanImportError("The q grid must be strictly increasing.")
    if (c[1:] < c[:-1]).any():
        raise ScanImportError("c must be non-decreasing in q (monotone band radius).")
    if (c < 0).any():
        raise ScanImportError("c must not be negative.")
    if (counts[1:] > counts[:-1]).any():
        raise ScanImportError("surviving_peaks must be non-increasing in q.")


def _check_survival(survival: pl.DataFrame, scan: pl.DataFrame) -> None:
    tau = survival["tau"].to_numpy()
    counts = survival["surviving_peaks"].to_numpy()
    if survival.height < 1 or tau[0] != 0.0:
        raise ScanImportError("The survival table must start at tau = 0.")
    if not (tau[1:] > tau[:-1]).all() or (counts[1:] > counts[:-1]).any():
        raise ScanImportError(
            "The survival table needs increasing tau and non-increasing surviving_peaks."
        )
    if int(scan["surviving_peaks"].max()) > int(counts[0]):
        raise ScanImportError("The scan counts more surviving peaks than the survival table has.")


def _record(source: Path, panel: ScanPanel) -> dict[str, Any]:
    path = source / RECORD_NAME
    if not path.is_file():
        raise ScanImportError(f"{source} has no {RECORD_NAME}; the provenance is required.")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ScanImportError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(record, dict):
        raise ScanImportError(f"{path} is not a JSON object.")
    config = record.get("config", {})
    checkpoint = config.get("checkpoint") if isinstance(config, dict) else None
    if not isinstance(checkpoint, dict) or "band_quantile" not in checkpoint:
        raise ScanImportError(f"{path} has no config.checkpoint.band_quantile.")
    graph = record.get("graph")
    if graph is not None and _graph_mismatch(graph, panel):
        raise ScanImportError(
            f"{path} records the graph {graph}, not {panel.as_dict()} of the state {panel.state!r}."
        )
    if not isinstance(record.get("artifacts", {}), dict):
        raise ScanImportError(f"{path} has an artifacts record that is not an object.")
    return record


def _expected_settings() -> dict[str, Any]:
    """``[bootstrap_smoothed_tree]`` of ``config/analysis.toml`` (read only)."""
    with (REPO_ROOT / "config" / "analysis.toml").open("rb") as stream:
        return tomllib.load(stream)["bootstrap_smoothed_tree"]


def _check_settings(checkpoint: dict[str, Any], source: Path) -> None:
    """Refuse a scan made with other draws, seed or band quantile than the configuration."""
    expected = _expected_settings()
    for key, label in (("n_replicates", "draws"), ("seed", "seed"), ("band_quantile", "band quantile")):
        recorded = checkpoint.get(key)
        if recorded is None:
            continue
        if isinstance(recorded, bool) or not isinstance(recorded, (int, float)) or recorded != expected[key]:
            raise ScanImportError(
                f"{source / RECORD_NAME} records {label} {recorded!r}, but config/analysis.toml "
                f"[bootstrap_smoothed_tree] has {expected[key]!r}: a scan with different "
                f"{label} is a different result."
            )


def _local_scan_product(output_root: Path, state: str) -> Path | None:
    """A scan product or stage output for ``state`` under ``output_root``, if one exists."""
    from ..results import processed

    for root, directory in processed._manifest_directories(output_root, "bootstrap_band_quantile_scan"):
        if processed._variant_state(root, output_root, "bootstrap_band_quantile_scan") == state:
            return directory
    roots = [output_root, *sorted((output_root / "variants").glob("*"))]
    for root in roots:
        stage = root / "analysis" / "bootstrap_band_quantile_scan"
        if (
            processed._variant_state(root, output_root, "bootstrap_band_quantile_scan") == state
            and (stage / SCAN_FILE).is_file()
        ):
            return stage
    return None


def _tree_peak_note(root: Path, state: str, survival: pl.DataFrame) -> str | None:
    """Compare the scan's total peak count with the nominal tree's persistence pairs."""
    pairs = root / "tree" / state / "persistence_pairs.parquet"
    if not pairs.is_file():
        return None
    in_tree = pl.read_parquet(pairs).height
    in_scan = int(survival["surviving_peaks"][0])
    if in_tree != in_scan:
        raise ScanImportError(
            f"The scan counts {in_scan} peaks but the nominal tree of {state!r} has {in_tree} "
            f"persistence pairs ({pairs}): this scan belongs to another graph."
        )
    return f"Graph confirmed against the tree: {in_scan} peaks in {pairs}."


def _count(checkpoint: dict[str, Any], key: str) -> int | None:
    value = checkpoint.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def import_band_quantile_scan(
    state: str,
    source: Path,
    *,
    processed_root: Path | None = None,
    output_root: Path | None = None,
) -> ImportedScan:
    """Validate ``source`` and write it to ``<processed_root>/band_quantile_scan/<state>/``.

    ``source`` may use the old (``scan.parquet``, ``survival.parquet``) or the current table
    names. Raises :class:`ScanImportError` for a state outside ``PANELS`` or a source that
    is missing a table or the provenance, has other columns, a q grid that is not 0..1,
    a ``c`` that is not monotone or a provenance of another graph. An existing target is
    replaced as a whole. ``processed_root`` and ``output_root`` default to those of the run
    context (``DUBANEVICS2026TOPOLOGICAL_PROCESSED_ROOT`` and ``..._OUTPUT_ROOT``). An FDR
    state is refused while a local scan product for it exists in the output root.
    """
    panel = _panel(state)
    context = RunContext()
    from ..results import processed

    root = processed.processed_root(context) if processed_root is None else Path(processed_root)
    if panel.fdr == "by":
        local = _local_scan_product(
            Path(context.output_root) if output_root is None else Path(output_root), state
        )
        if local is not None:
            raise ScanImportError(
                f"A local scan product for {state!r} exists ({local}); the local product wins, "
                "so rerun the scan recipe (`just bootstrap-band-scans`) instead of importing."
            )
    source = Path(source)
    if not source.is_dir():
        raise ScanImportError(f"{source} is not a directory.")
    scan_path = _source_table(source, SCAN_FILE)
    survival_path = _source_table(source, SURVIVAL_FILE)
    scan = _read(scan_path, SCAN_COLUMNS)
    survival = _read(survival_path, SURVIVAL_COLUMNS)
    _check_scan(scan)
    _check_survival(survival, scan)
    record = _record(source, panel)
    graph = record.get("graph")
    if graph is None:
        confirmed = _tree_peak_note(root, state, survival)
        note = confirmed or (
            f"Note: {RECORD_NAME} records no graph, so the graph could not be confirmed "
            f"from the provenance; it is taken to be the state {state!r}."
        )
    elif graph.get("variant") != panel.variant:
        note = (
            f"Note: recorded under the earlier variant name {graph.get('variant')!r} "
            f"(now {panel.variant!r}); threshold and FDR match the state {state!r}."
        )
    else:
        note = None
    checkpoint = record["config"]["checkpoint"]
    _check_settings(checkpoint, source)
    band_quantile = float(checkpoint["band_quantile"])
    if scan.filter(pl.col("q") == band_quantile).height != 1:
        raise ScanImportError(f"The band quantile {band_quantile:g} is not a point of the q grid.")
    renamed = {scan_path.name: SCAN_FILE, survival_path.name: SURVIVAL_FILE}
    artifacts = record.get("artifacts")
    if artifacts is not None:
        for table in (scan_path, survival_path):
            recorded = artifacts.get(table.name)
            if recorded is not None and recorded != checkpoint_identity.sha256_of(table):
                raise ScanImportError(
                    f"{table.name} does not match the hash in {RECORD_NAME}; the folder is damaged."
                )
        record = {
            **record,
            "artifacts": {renamed.get(name, name): digest for name, digest in artifacts.items()},
        }
    target = root / SCAN_DIR_NAME / state
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{state}.import-", dir=target.parent))
    backup = staging.with_name(staging.name + ".old")
    try:
        shutil.copyfile(scan_path, staging / SCAN_FILE)
        shutil.copyfile(survival_path, staging / SURVIVAL_FILE)
        (staging / RECORD_NAME).write_text(
            json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        # The whole folder is swapped in, so a failure above leaves the target as it was.
        if target.exists():
            target.rename(backup)
        try:
            staging.rename(target)
        except OSError:
            if backup.exists():
                backup.rename(target)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)
    return ImportedScan(
        state=state,
        target=target,
        draws=_count(checkpoint, "n_replicates"),
        seed=checkpoint.get("seed") if isinstance(checkpoint.get("seed"), int) else None,
        band_quantile=band_quantile,
        note=note,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import a band-quantile scan folder into data/processed/band_quantile_scan/<state>."
    )
    parser.add_argument("state", help=f"one of {', '.join(STATES)}")
    parser.add_argument("source", type=Path, help="folder with the two scan tables and provenance.json")
    args = parser.parse_args(argv)
    try:
        imported = import_band_quantile_scan(args.state, args.source)
    except ScanImportError as error:
        print(f"Not imported: {error}", file=sys.stderr)
        return 1
    print(imported.describe())
    print("Run `just processed-manifest` to refresh MANIFEST.tsv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
