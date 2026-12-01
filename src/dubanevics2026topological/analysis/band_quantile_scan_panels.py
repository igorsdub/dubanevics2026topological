"""The four graphs of the band-quantile scan figure.

A 2x2: the columns are the Papkou and the Topographer threshold, the rows no FDR (top)
and Benjamini-Yekutieli at nominal q = 0.05 (bottom). Each panel is the scan of one
processed state (``data/processed/band_quantile_scan/<state>/``); this module only
names the panels and reads scan tables that were already written. The scan stage
publishes the scan of any of the four variants whose bootstrap result exists. The two
BY states are required; a no-FDR state is drawn when its folder exists and left out
otherwise, so the figure renders as one row of the BY panels when no no-FDR bootstrap
result has been produced.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from ..labels import graph_label
from .bootstrap_band_quantile_scan import LEGACY_FILES, SCAN_FILE, SURVIVAL_FILE

ROOT = Path(__file__).resolve().parents[3]
SCAN_DIR_NAME = "band_quantile_scan"


@dataclass(frozen=True)
class ScanPanel:
    """One cell of the figure."""

    threshold: str
    fdr: str
    q: float | None
    variant: str
    state: str
    row_title: str
    column_title: str

    def as_dict(self) -> dict[str, Any]:
        """Identity recorded on a scan, with no threshold number."""
        record = {"threshold": self.threshold, "fdr": self.fdr, "variant": self.variant}
        if self.q is not None:
            record["q"] = self.q
        return record


# Column-major: the Papkou column (no FDR, BY), then the Topographer column. Panel titles
# are the strict state labels of ``labels.py``.
PANELS: tuple[ScanPanel, ...] = (
    ScanPanel(
        "published",
        "none",
        None,
        "threshold=published_fdr=none",
        "published",
        graph_label("published"),
        "no FDR",
    ),
    ScanPanel(
        "published",
        "by",
        0.05,
        "threshold=published_fdr=by_q=0.05",
        "published_by",
        graph_label("published_by"),
        "BY q = 0.05",
    ),
    ScanPanel(
        "candidate",
        "none",
        None,
        "threshold=reflected_fdr=none",
        "reflected",
        graph_label("reflected"),
        "no FDR",
    ),
    ScanPanel(
        "candidate",
        "by",
        0.05,
        "threshold=reflected_fdr=by_q=0.05",
        "reflected_by",
        graph_label("reflected_by"),
        "BY q = 0.05",
    ),
)
# The bootstrap stage publishes its draw evidence for the BY selections only (``BY_VARIANT``);
# the scan stage publishes the scan of any of the four variants (``SCAN_VARIANT``).
BY_VARIANT = {panel.variant: panel for panel in PANELS if panel.fdr == "by"}
SCAN_VARIANT = {panel.variant: panel for panel in PANELS}
BY_STATE = {panel.state: panel for panel in PANELS}


def variant_declaration(variant: str) -> dict[str, Any]:
    """The candidate-threshold declaration of ``config/variants/<variant>.toml``."""
    from ..analysis import LEGACY_VARIANT_NAMES

    variant = LEGACY_VARIANT_NAMES.get(variant, variant)
    path = ROOT / "config" / "variants" / f"{variant}.toml"
    with path.open("rb") as stream:
        table = tomllib.load(stream)
    return dict(table["clamped"]["candidate_functional_threshold"])


def scan_panel_for_variant(
    variant: str | None, settings: dict[str, Any] | None = None
) -> ScanPanel | None:
    """Return the panel a scan job is producing: any of the four cells.

    A named variant is one of the four cells. A job with no variant is the
    Candidate BY panel only when its declaration equals that variant file.
    """
    return _panel_for_variant(variant, settings, SCAN_VARIANT)


def panel_for_variant(
    variant: str | None, settings: dict[str, Any] | None = None
) -> ScanPanel | None:
    """Return the BY panel a bootstrap job is producing (the no-FDR cells have none).

    A named variant is one of the BY cells. A job with no variant is the
    Candidate BY panel only when its declaration equals that variant file.
    """
    return _panel_for_variant(variant, settings, BY_VARIANT)


def _panel_for_variant(
    variant: str | None,
    settings: dict[str, Any] | None,
    cells: dict[str, ScanPanel],
) -> ScanPanel | None:
    if variant:
        from ..analysis import LEGACY_VARIANT_NAMES

        return cells.get(LEGACY_VARIANT_NAMES.get(variant, variant))
    if settings is None:
        return None
    declared = settings.get("analysis", {}).get("clamped", {}).get(
        "candidate_functional_threshold"
    )
    candidate_by = BY_VARIANT["threshold=reflected_fdr=by_q=0.05"]
    if declared == variant_declaration(candidate_by.variant):
        return candidate_by
    return None


def _tables(directory: Path) -> bool:
    return (directory / SCAN_FILE).is_file() and (directory / SURVIVAL_FILE).is_file()


def _old_named(directory: Path) -> bool:
    """True when ``directory`` has the old-named tables (``scan.parquet``, ``survival.parquet``) and not the current ones."""
    return not _tables(directory) and any((directory / name).is_file() for name in LEGACY_FILES)


def _old_named_advice(processed_root: Path, panel: ScanPanel) -> str | None:
    """What to do when the state's folder holds old-named tables, else ``None``."""
    directory = processed_root / SCAN_DIR_NAME / panel.state
    if not _old_named(directory):
        return None
    return (
        f"{panel.state}: old-named tables ({' / '.join(LEGACY_FILES)}) found in {directory}, "
        f"run `just import-band-quantile-scan {panel.state} {directory}` to rename them "
        "(it does not recompute)"
    )


def _read_panel(directory: Path, panel: ScanPanel) -> dict[str, Any]:
    record_path = directory / "provenance.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    checkpoint = record.get("config", {}).get("checkpoint", {})
    recorded = checkpoint.get("n_replicates")
    return {
        "panel": panel,
        "scan": pl.read_parquet(directory / SCAN_FILE),
        "survival": pl.read_parquet(directory / SURVIVAL_FILE),
        # The number of bootstrap draws the scan was made from; ``None`` when its
        # provenance records none (the figure then prints no draw count for the panel).
        "draws": int(recorded) if isinstance(recorded, int) and recorded > 0 else None,
        "summary_settings": {
            "band_quantile": float(checkpoint.get("band_quantile", 0.95)),
            "n_replicates": int(checkpoint.get("n_replicates", 0)),
            "seed": int(checkpoint.get("seed", 0)),
        },
    }


def iter_scan_dirs(processed_root: Path) -> list[Path]:
    """Directories ``<processed_root>/band_quantile_scan/<state>/`` that hold a scan and a survival table."""
    return [
        directory
        for directory in sorted((processed_root / SCAN_DIR_NAME).glob("*/"))
        if directory.is_dir() and _tables(directory)
    ]


def _produce(processed_root: Path, panel: ScanPanel, *, short: bool = False) -> str:
    """How to get the no-FDR panel: rename old-named tables, or run its bootstrap recipe."""
    old = _old_named_advice(processed_root, panel)
    if old is not None:
        return old if short else f"Old-named tables found, {old.split(': ', 1)[1]}."
    recipe = f'`just bootstrap-band-quantile-scan-by "{panel.variant}"`'
    if short:
        return f"produce {panel.state} with {recipe} (a full 10,000-draw bootstrap per recipe)"
    return (
        f"Produce the partner with {recipe} "
        f"(or `just import-band-quantile-scan {panel.state} <source-dir>`)."
    )


def load_grid(processed_root: Path) -> list[dict[str, Any]]:
    """Load the panels in figure order.

    The directory name is the panel's identity (``published``, ``published_by``,
    ``reflected``, ``reflected_by``). The BY panels are required: ``FileNotFoundError``
    names every missing one. A no-FDR panel is included when its scan was published and
    left out otherwise, with a one-line message naming the missing states and the recipe
    that produces each. With exactly one no-FDR scan present the grid draws the two BY
    panels only and the message names the ignored lone scan and its missing partner.
    Nothing is recomputed.
    """
    located = {
        directory.name: _read_panel(directory, BY_STATE[directory.name])
        for directory in iter_scan_dirs(processed_root)
        if directory.name in BY_STATE
    }
    missing = [
        panel for panel in PANELS if panel.fdr == "by" and panel.state not in located
    ]
    if missing:
        names = ", ".join(panel.state for panel in missing)
        old = [text for panel in missing if (text := _old_named_advice(processed_root, panel))]
        hint = (
            " Old-named files exist: " + "; ".join(old) + "; or rerun `just bootstrap-band-scans`."
            if old
            else ""
        )
        raise FileNotFoundError(
            f"Band-quantile scan panels are missing ({names}) under "
            f"{processed_root / SCAN_DIR_NAME}: run `just bootstrap-band-quantile-scan` "
            f"for each BY variant, `just all` or `just fetch-data`.{hint}"
        )
    absent = [
        panel for panel in PANELS if panel.fdr == "none" and panel.state not in located
    ]
    if len(absent) == 1:
        lone = next(panel for panel in PANELS if panel.fdr == "none" and panel.state in located)
        located.pop(lone.state)
        print(
            f"Band-quantile scan grid: the lone no-FDR scan {lone.state} is ignored because "
            f"its partner {absent[0].state} is missing; drawing the two FDR panels only. "
            f"{_produce(processed_root, absent[0])}",
            flush=True,
        )
    elif absent:
        names = ", ".join(panel.state for panel in absent)
        advice = "; ".join(_produce(processed_root, panel, short=True) for panel in absent)
        print(
            f"Band-quantile scan grid: no-FDR panel(s) not drawn ({names}) because "
            f"{processed_root / SCAN_DIR_NAME} has no scan for them; {advice}.",
            flush=True,
        )
    return [located[panel.state] for panel in PANELS if panel.state in located]
