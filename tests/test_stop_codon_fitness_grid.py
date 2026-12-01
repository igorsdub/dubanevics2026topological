"""Supplementary S17, the stop-codon grid: structure, order, titles, legend strings and counts."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dubanevics2026topological.figures import registry
from dubanevics2026topological.figures import stop_codon_fitness as scf
from dubanevics2026topological.figures._charts import FIVE_POINT_STAR
from dubanevics2026topological.figures._hexbin import HEXAGON_PATH

ROOT = Path(__file__).parents[1]
THRESHOLD = -0.5


def _payload() -> dict:
    """9-nt sequences: two peaks in every (stop codon, position) cell, plus the wild type and background rows."""
    rows = [("GCCGATCTC", 0.0, 0.03, 0), ("GCCGATCTA", -0.9, 0.05, 0)]
    peaks: list[str] = []
    rng = np.random.default_rng(5)
    for codon in scf.STOP_CODONS:
        for position in scf.POSITIONS:
            made = 0
            for a in "ACG":
                for b in "ACG":
                    filler = a + b + "C"
                    codons = {
                        1: [codon, "GAT", filler],
                        2: ["GCC", codon, filler],
                        3: [filler, "GAT", codon],
                    }[position]
                    sequence = "".join(codons)
                    if scf.single_stop(sequence) != (codon, position):
                        continue
                    rows.append((sequence, float(rng.normal(-0.8, 0.2)), 0.04, 1))
                    made += 1
                    if made <= 2:
                        peaks.append(sequence)
    frame = pl.DataFrame(rows, schema=["dna_sequence", "s", "se_pooled", "stop_codon_count"], orient="row")
    return {"growth_rates": frame, "peak_sequences": peaks}


def _settings() -> dict:
    figures = tomllib.loads((ROOT / "config" / "figures.toml").read_text("utf-8"))
    figures["figures"][scf.GRID_ID].update(panel_size=120)
    return {"figures": figures, "analysis": {"clamped": {"published_functional_threshold": THRESHOLD}}}


def _spec() -> dict:
    return scf.build_stop_codon_fitness_grid_figure(_payload(), _settings()).to_dict()


def _marks(layer: dict) -> dict:
    mark = layer["mark"]
    return mark if isinstance(mark, dict) else {"type": mark}


def _rows(spec: dict, layer: dict) -> list[dict]:
    data = layer["data"]
    return data["values"] if "values" in data else spec["datasets"][data["name"]]


def _panels(spec: dict) -> list[list[dict]]:
    cells = spec["vconcat"][0]["concat"]
    return [cells[start : start + 3] for start in range(0, len(cells), 3)]


def _texts(panel: dict) -> list[str]:
    return [
        layer["data"]["values"][0]["label"]
        for layer in panel["layer"]
        if _marks(layer)["type"] == "text" and "values" in layer["data"] and "label" in layer["data"]["values"][0]
    ]


def test_the_grid_has_nine_panels_in_three_rows_of_three() -> None:
    grid = _panels(_spec())
    assert len(grid) == 3 and all(len(row) == 3 for row in grid)


def test_columns_are_the_amino_acid_positions_titled_as_in_s16() -> None:
    spec = _spec()
    top = _panels(spec)[0]
    assert [panel["title"]["text"] for panel in top] == ["AA position 26", "AA position 27", "AA position 28"]
    for panel in top:
        assert panel["title"]["fontWeight"] == "bold" and panel["title"]["anchor"] == "middle"
    for row in _panels(spec)[1:]:
        assert all("title" not in panel for panel in row)


def test_rows_are_the_stop_codons_tga_tag_taa_with_a_bold_label_on_the_left_panel() -> None:
    spec = _spec()
    expected = ["TGA (&)", "TAG (^)", "TAA (%)"]
    for row, label in zip(_panels(spec), expected, strict=True):
        left = [
            layer
            for layer in row[0]["layer"]
            if _marks(layer)["type"] == "text" and _marks(layer).get("angle") == 270
        ]
        assert [layer["data"]["values"][0]["label"] for layer in left] == [label]
        assert _marks(left[0])["fontWeight"] == "bold"
        for panel in row[1:]:
            assert not [layer for layer in panel["layer"] if _marks(layer).get("angle") == 270]


def test_the_legend_strings_and_counts_equal_s16() -> None:
    payload = _payload()
    spec = _spec()
    single = scf.with_peak_flag(scf.single_stop_sequences(payload["growth_rates"]), payload["peak_sequences"])
    for row, codon in zip(_panels(spec), scf.STOP_CODONS, strict=True):
        for panel, position in zip(row, scf.POSITIONS, strict=True):
            group = single.filter((pl.col("stop_codon") == codon) & (pl.col("position") == position))
            peaks = int(group["is_peak"].sum())
            labels = _texts(panel)
            assert f"stop sequences ({group.height})" in labels
            assert f"stop peaks ({peaks})" in labels
            circles = next(layer for layer in panel["layer"] if _marks(layer)["type"] == "circle")
            assert len(_rows(spec, circles)) == group.height
            triangles = next(layer for layer in panel["layer"] if _marks(layer).get("shape") == "triangle-up" and "fill" in _marks(layer) and "data" in layer and layer["data"] != {})
            assert len(_rows(spec, triangles)) >= peaks  # the legend glyph has one row of its own


def test_every_panel_has_the_density_the_crimson_circles_the_unoutlined_triangles_and_the_threshold() -> None:
    spec = _spec()
    crimson = _settings()["figures"]["rendering"]["stop_codon_color"]
    for row in _panels(spec):
        for panel in row:
            shapes = [_marks(layer).get("shape") for layer in panel["layer"]]
            assert shapes[0] == HEXAGON_PATH
            circle = next(layer for layer in panel["layer"] if _marks(layer)["type"] == "circle")
            assert _marks(circle)["color"] == crimson and _marks(circle)["opacity"] == 0.3
            filled = [layer for layer in panel["layer"] if _marks(layer).get("shape") == "triangle-up" and _marks(layer).get("fill") == crimson]
            assert filled and all("stroke" not in _marks(layer) for layer in filled)
            rules = [layer for layer in panel["layer"] if _marks(layer)["type"] == "rule"]
            assert len(rules) == 1 and _rows(spec, rules[0])[0]["raw_fitness"] == THRESHOLD


def test_axes_follow_figure_six_and_labels_stand_on_the_left_column_and_bottom_row_only() -> None:
    spec = _spec()
    grid = _panels(spec)
    for r, row in enumerate(grid):
        for c, panel in enumerate(row):
            circle = next(layer for layer in panel["layer"] if _marks(layer)["type"] == "circle")
            x_axis = circle["encoding"]["x"]["axis"]
            y_axis = circle["encoding"]["y"]["axis"]
            assert x_axis["values"] == [0.0, 0.04, 0.08, 0.12]
            assert y_axis["values"] == pytest.approx([-1.2, THRESHOLD, 0.0, 1.4])
            assert (x_axis["labels"], x_axis.get("title") is not None) == (r == 2, r == 2)
            assert (y_axis["labels"], y_axis.get("title") is not None) == (c == 0, c == 0)
            assert circle["encoding"]["x"]["scale"]["domain"] == pytest.approx([-0.006, 0.126])
            assert circle["encoding"]["y"]["scale"]["domain"] == pytest.approx([-1.2, 1.4])


def test_the_legend_line_under_the_grid_has_the_bar_the_star_and_the_threshold() -> None:
    spec = _spec()
    assert len(spec["vconcat"]) == 2
    legend = spec["vconcat"][1]
    labels = [
        layer["data"]["values"][0]["label"]
        for layer in legend["layer"]
        if _marks(layer)["type"] == "text"
    ]
    assert labels[0] == "Sequences" and "Wild type" in labels and "Papkou threshold" in labels
    bold = next(layer for layer in legend["layer"] if _marks(layer).get("fontWeight") == "bold")
    assert bold["data"]["values"][0]["label"] == "Sequences"
    assert any(_marks(layer)["type"] == "rect" for layer in legend["layer"])
    assert any(_marks(layer)["type"] == "rule" and _marks(layer)["strokeDash"] for layer in legend["layer"])


def test_the_nine_panels_are_one_concat_with_columns_aligned_across_rows() -> None:
    grid = _spec()["vconcat"][0]
    assert grid["columns"] == 3 and len(grid["concat"]) == 9
    assert grid["align"] == {"row": "each", "column": "all"}


def test_the_legend_star_has_the_size_colour_and_shape_of_the_panel_star() -> None:
    spec = _spec()
    panel_star = next(
        _marks(layer)
        for layer in _panels(spec)[0][0]["layer"]
        if _marks(layer).get("shape") == FIVE_POINT_STAR
    )
    legend_star = next(
        _marks(layer)
        for layer in spec["vconcat"][1]["layer"]
        if _marks(layer).get("shape") == FIVE_POINT_STAR
    )
    for key in ("shape", "size", "color", "opacity"):
        assert legend_star[key] == panel_star[key]


def test_the_figure_is_registered_as_supplementary_s17() -> None:
    spec = registry.get_spec(scf.GRID_ID)
    assert spec.default is True
    assert spec.inputs == {"growth_rates", "four_graph_comparisons"}
    assert spec.config_table == scf.GRID_ID
    manuscript = tomllib.loads((ROOT / "config" / "manuscript.toml").read_text("utf-8"))
    (entry,) = [e for e in manuscript["figure"] if e.get("number") == "S17"]
    assert entry == {"section": "supplementary", "number": "S17", "desc": "stop_codon_fitness_grid", "source": scf.GRID_ID}
