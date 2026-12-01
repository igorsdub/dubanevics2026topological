"""Move products made by older code aside, so one label has one current product.

A product's identity includes the digests of its stage code, so after any code change the
same hashless label (``<kind>__<params>``) is published under a new ``_hash=<id8>`` folder
and the old folder stays beside it; a later lookup is then ambiguous. ``supersede_stale``
(called by every publish) and ``prune`` (``just prune-superseded``) move the older folder
to ``<output root>/.superseded/<kind>/<folder>``. Nothing is deleted, except that an
earlier copy of the same folder name in ``.superseded`` is replaced.

A product is stale relative to another when both are of the same covered kind, carry the
same hashless label and run fields, and have the same scientific identity once the code
digests (keys ending in ``code_digest``) are removed. The input checksums must be equal (a rebuild on other inputs is a different product that callers
select by ``data_provenance``); the parents may differ, since they change whenever an
upstream product is rebuilt by new code. Products that differ in any other
identity field (for example ``bootstrap_codon_entropy`` by ``functional_selection``)
coexist and are never touched.

Only ``<output root>/<kind>/`` of the covered kinds is scanned. Checkpoints (``checkpoints/``,
``analysis/``, ``bootstrap_smoothed_tree``, ``.replaced-*``), the ``bootstrap`` product kind,
variant roots other than the one passed, and ``data/processed`` are never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dubanevics2026topological.results.context import RunContext

SUPERSEDED_DIRNAME = ".superseded"

# Every kind published through ``landscape.products._publish`` except ``bootstrap`` (a checkpoint
# holder, keyed by its own checkpoint identity).
SUPERSEDABLE_KINDS: tuple[str, ...] = (
    "landscape",
    "tree",
    "leaves",
    "tree_layout",
    "tree_annotations",
    "landscape_summary",
    "ridges",
    "ridge_entropy_sweeps",
    "merge_flow",
    "threshold_diagnostics",
    "graph_tree_persistence",
    "bootstrap_codon_entropy",
    "bootstrap_band_quantile_scan",
    "pooled_scatter",
    "peak_panel_summary",
)


def hashless_label(folder_name: str) -> str:
    """The folder name without its trailing ``_hash=<id8>``."""
    head, separator, _ = folder_name.rpartition("_hash=")
    return head if separator else folder_name


def _read(directory: Path) -> dict[str, Any] | None:
    try:
        return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _strip_code(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_code(item)
            for key, item in value.items()
            if not str(key).endswith("code_digest")
        }
    if isinstance(value, list):
        return [_strip_code(item) for item in value]
    return value


def _same_product(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first.get("product_type") == second.get("product_type") and (
        _strip_code(first.get("scientific_identity", {}))
        == _strip_code(second.get("scientific_identity", {}))
        and first.get("run_fields", {}) == second.get("run_fields", {})
        and first.get("data_provenance", {}) == second.get("data_provenance", {})
    )


def _folders(output_root: Path, kind: str) -> list[Path]:
    base = output_root / kind
    if not base.is_dir():
        return []
    return sorted(
        path
        for path in base.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and (path / "manifest.json").is_file()
    )


def _move_aside(output_root: Path, kind: str, folder: Path) -> Path:
    destination = output_root / SUPERSEDED_DIRNAME / kind / folder.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    os.replace(folder, destination)
    return destination


def supersede_stale(output_root: Path, kind: str, current: Path) -> list[Path]:
    """Move the older products of ``current``'s label, kind and identity aside.

    Returns the folders moved (their new location). A kind that is not covered, or a
    ``current`` that is not directly under ``<output root>/<kind>/``, is left alone.
    """
    output_root, current = Path(output_root), Path(current)
    if kind not in SUPERSEDABLE_KINDS or current.parent != output_root / kind:
        return []
    manifest = _read(current)
    if manifest is None:
        return []
    label = hashless_label(current.name)
    moved: list[Path] = []
    for folder in _folders(output_root, kind):
        if folder.name == current.name or hashless_label(folder.name) != label:
            continue
        other = _read(folder)
        if other is not None and _same_product(manifest, other):
            moved.append(_move_aside(output_root, kind, folder))
    return moved


def _output_roots(output_root: Path) -> list[Path]:
    variants = output_root / "variants"
    return [
        output_root,
        *(
            sorted(p for p in variants.iterdir() if p.is_dir())
            if variants.is_dir()
            else []
        ),
    ]


def prune(output_root: Path) -> list[tuple[Path, Path]]:
    """Apply the rule over ``output/`` and each ``output/variants/<variant>/``.

    In every group of one label and identity the newest product by ``created_at``
    stays. Returns ``(old folder, new folder)`` pairs; empty when nothing is stale.
    """
    moved: list[tuple[Path, Path]] = []
    for root in _output_roots(Path(output_root)):
        for kind in SUPERSEDABLE_KINDS:
            groups: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
            for folder in _folders(root, kind):
                manifest = _read(folder)
                if manifest is not None:
                    groups.setdefault(hashless_label(folder.name), []).append(
                        (folder, manifest)
                    )
            for members in groups.values():
                ordered = sorted(
                    members, key=lambda m: (str(m[1].get("created_at", "")), m[0].name)
                )
                for index, (folder, manifest) in enumerate(ordered):
                    if any(
                        _same_product(manifest, later)
                        for _, later in ordered[index + 1 :]
                    ):
                        moved.append((folder, _move_aside(root, kind, folder)))
    return moved


def main(argv: Sequence[str] | None = None) -> int:
    """Move superseded products of ``output/`` aside (``just prune-superseded``)."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.output_root or RunContext().output_root
    moved = prune(Path(root))
    for old, new in moved:
        print(f"{old} -> {new}")
    if not moved:
        print(
            "Nothing to move: no product has a newer one of the same label and identity."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
