"""Renderer checks for the four-graph peak-uncertainty publication figure."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from xml.etree import ElementTree

import altair as alt
import polars as pl
import pytest
import vl_convert as vlc

from dubanevics2026topological import figures
from dubanevics2026topological.figures.peak_uncertainty import (
    PANEL_GRID,
    PANEL_VARIANTS,
)
from dubanevics2026topological.figures._hexbin import HEXAGON_PATH

FIGURE_ID = "peak_uncertainty"
ROOT = Path(__file__).resolve().parents[1]

# Distinct synthetic numbers per variant, so a panel that read another variant's data
# or repeated one panel's numbers would show. The figure prints them as given.
VALUES = {
    "threshold=published_fdr=none": {
        "threshold": -0.5, "peak_count": 11, "functional_sequence_count": 1111,
        "nonfunctional_sequence_count": 2222, "uncertain_sequence_count": None,
        "largest_component_vertex_count": 3333, "fdr_method": None, "fdr_q": None,
    },
    "threshold=reflected_fdr=none": {
        "threshold": -0.25, "peak_count": 22, "functional_sequence_count": 4444,
        "nonfunctional_sequence_count": 5555, "uncertain_sequence_count": None,
        "largest_component_vertex_count": 6666, "fdr_method": None, "fdr_q": None,
    },
    "threshold=published_fdr=by_q=0.05": {
        "threshold": -0.4, "peak_count": 33, "functional_sequence_count": 7777,
        "nonfunctional_sequence_count": 8888, "uncertain_sequence_count": 99,
        "largest_component_vertex_count": 12345, "fdr_method": "by", "fdr_q": 0.05,
    },
    "threshold=reflected_fdr=by_q=0.05": {
        "threshold": -0.3, "peak_count": 44, "functional_sequence_count": 100,
        "nonfunctional_sequence_count": 200, "uncertain_sequence_count": 300,
        "largest_component_vertex_count": 400, "fdr_method": "by", "fdr_q": 0.05,
    },
}
THRESHOLDS = {variant: values["threshold"] for variant, values in VALUES.items()}


def _panel(index: int, variant: str) -> dict:
    """One variant's saved panel: its own scatter (a peak at its own fitness) and diagnostics."""
    scatter = pl.DataFrame(
        {
            "dna_sequence": ["wt", f"peak_{variant}", f"valley_{variant}"],
            "aa_sequence": ["WT", "P", "V"],
            "raw_fitness": [0.0, 0.1 * (index + 1), -0.2],
            "standard_error": [0.06, 0.04, 0.08],
            "is_peak": [False, True, False],
        }
    )
    return {
        "scatter": scatter,
        "diagnostics": {**VALUES[variant], "wild_type_sequence": "wt", "variant": variant},
    }


def _panels() -> dict:
    return {variant: _panel(index, variant) for index, variant in enumerate(PANEL_VARIANTS)}


def _payload() -> dict:
    return {"panels": _panels()}


def _render(payload=None, settings=None):
    return figures.render_payload(
        figures.get_spec(FIGURE_ID), payload or _payload(), settings or _settings(), "vanilla"
    )


def _grid(spec):
    """The 2x2 grid (an hconcat of two columns); the legend row sits under it."""
    return spec["vconcat"][0] if "vconcat" in spec and "hconcat" not in spec else spec


def _cells(spec):
    """The four cells in row-major order: columns are graphs, rows are selections."""
    columns = _grid(spec)["hconcat"]
    return [column["vconcat"][row] for row in range(2) for column in columns]


def _panels_of(spec):
    return [_scatter(cell) for cell in _cells(spec)]


def test_public_figure_route_builds_2x2_with_shared_scales_and_dashed_threshold() -> None:
    chart = _render()
    assert isinstance(chart, alt.TopLevelMixin)
    spec = chart.to_dict()

    # 2 columns (hconcat) x 2 rows (vconcat each)
    assert len(_grid(spec)["hconcat"]) == 2
    col0, col1 = _grid(spec)["hconcat"]
    assert len(col0["vconcat"]) == len(col1["vconcat"]) == 2
    # Columns are the graph (Papkou | Topographer), rows the selection (no FDR above BY FDR).
    # Each panel is titled by its strict state label; columns carry no heading of their own.
    assert "title" not in col0 and "title" not in col1
    assert [cell["title"]["text"] for cell in col0["vconcat"]] == ["Papkou", "Papkou-FDR"]
    assert [cell["title"]["text"] for cell in col1["vconcat"]] == [
        "Topographer",
        "Topographer-FDR",
    ]
    left_scatter = col0["vconcat"][0]
    right_scatter = col1["vconcat"][0]
    assert left_scatter["width"] == right_scatter["width"] == 300
    assert left_scatter["height"] == right_scatter["height"] == 300
    assert all(
        panel["width"] == panel["height"] == 300 for panel in _panels_of(spec)
    )

    # The grey hexagon density sits on the same scales as the vector marks.
    cloud = next(
        layer
        for layer in left_scatter["layer"]
        if layer.get("mark", {}).get("shape") == HEXAGON_PATH
    )
    assert cloud["mark"]["clip"] is True
    assert cloud["encoding"]["color"]["scale"]["type"] == "log"
    assert cloud["encoding"]["color"]["scale"]["range"] == ["#d9d9d9", "#252525"]
    assert cloud["encoding"]["color"]["legend"] is None
    left_x = cloud["encoding"]["x"]["scale"]["domain"]
    right_x = right_scatter["layer"][0]["encoding"]["x"]["scale"]["domain"]
    left_y = cloud["encoding"]["y"]["scale"]["domain"]
    right_y = right_scatter["layer"][0]["encoding"]["y"]["scale"]["domain"]
    assert left_x == right_x
    assert left_y == right_y

    peak_layer = next(
        layer
        for layer in left_scatter["layer"]
        if layer.get("mark", {}).get("shape") == "triangle-up"
        and layer.get("encoding", {}).get("x", {}).get("field") == "standard_error"
    )
    plotted = spec["datasets"][peak_layer["data"]["name"]]
    wild_type = [row for row in plotted if row["dna_sequence"] == "wt"]
    assert [row["raw_fitness"] for row in wild_type] == [0.0]
    # The sequence density is hexagons, not an inline point table.
    assert all(row["is_peak"] or row["dna_sequence"] == "wt" for row in plotted)
    assert any(row.get("is_peak") for row in plotted)

    # Dashed threshold rule on every panel (rule strokeDash), no dotted rule.
    rule_dashes = [
        layer["mark"]["strokeDash"]
        for panel in _panels_of(spec)
        for layer in panel["layer"]
        if layer.get("mark", {}).get("type") == "rule"
    ]
    assert rule_dashes == [[5, 4]] * 4
    text_spec = str(spec)
    assert "q-value" not in text_spec
    assert "retained_peak_count" not in text_spec


def test_each_panel_reads_its_own_variant_and_no_panel_repeats_another() -> None:
    spec = _render().to_dict()
    names = []
    order = [variant for row in PANEL_GRID for variant in row]
    for variant, panel in zip(order, _panels_of(spec), strict=True):
        peak_layer = next(
            layer
            for layer in panel["layer"]
            if layer.get("mark", {}).get("shape") == "triangle-up"
            and layer.get("encoding", {}).get("x", {}).get("field") == "standard_error"
        )
        name = peak_layer["data"]["name"]
        names.append(name)
        assert name == f"{variant}_measurements"
        plotted = spec["datasets"][name]
        peak_rows = [row for row in plotted if row["is_peak"]]
        # This variant's own peak, at this variant's own fitness.
        fitness = 0.1 * (PANEL_VARIANTS.index(variant) + 1)
        assert [(row["dna_sequence"], row["raw_fitness"]) for row in peak_rows] == [
            (f"peak_{variant}", fitness)
        ]
        rule = next(l for l in panel["layer"] if l.get("mark", {}).get("type") == "rule")
        assert spec["datasets"][rule["data"]["name"]][0]["functional_threshold"] == THRESHOLDS[variant]
    assert len(set(names)) == 4
    # Four different thresholds, four different datasets.
    assert len({tuple(map(str, spec["datasets"][name])) for name in names}) == 4


def test_a_variant_missing_from_the_payload_is_an_error_not_a_repeat() -> None:
    payload = _payload()
    del payload["panels"]["threshold=reflected_fdr=none"]
    with pytest.raises(ValueError, match="threshold=reflected_fdr=none"):
        _render(payload)


def test_top_row_is_nominal_and_bottom_row_fdr_corrected() -> None:
    assert PANEL_GRID == (
        ("threshold=published_fdr=none", "threshold=reflected_fdr=none"),
        ("threshold=published_fdr=by_q=0.05", "threshold=reflected_fdr=by_q=0.05"),
    )
    payload = _payload()
    payload["panels"]["threshold=reflected_fdr=by_q=0.05"]["diagnostics"]["fdr_method"] = None
    with pytest.raises(ValueError, match="disagree|FDR-corrected"):
        _render(payload)


def test_the_figure_no_longer_reads_the_manuscript_quantity_registry() -> None:
    import inspect

    from dubanevics2026topological.figures import peak_uncertainty as module

    assert "manuscript_quantities" not in inspect.getsource(module)
    assert "manuscript_quantities" not in figures.get_spec(FIGURE_ID).inputs
    assert figures.get_spec(FIGURE_ID).inputs == {"peak_panels"}


def test_titles_and_subtitles_state_threshold_fdr_setting_peaks_and_sequence_counts() -> None:
    spec = _render().to_dict()
    panels = {
        variant: cell
        for variant, cell in zip(
            [variant for row in PANEL_GRID for variant in row],
            _cells(spec),
            strict=True,
        )
    }
    threshold_line = "Papkou et al. (2023) · Functional threshold = {}"
    assert panels["threshold=published_fdr=none"]["title"]["subtitle"] == [
        "11 peaks",
        threshold_line.format("-0.500"),
        "1,111 functional sequences",
        "2,222 non-functional sequences",
        "Largest component: 3,333 sequences",
    ]
    assert panels["threshold=reflected_fdr=none"]["title"]["subtitle"] == [
        "22 peaks",
        threshold_line.format("-0.250"),
        "4,444 functional sequences",
        "5,555 non-functional sequences",
        "Largest component: 6,666 sequences",
    ]
    # The Uncertain class exists only where the variant has it (the BY selections).
    assert panels["threshold=published_fdr=by_q=0.05"]["title"]["subtitle"] == [
        "33 peaks",
        threshold_line.format("-0.400"),
        "7,777 functional sequences",
        "99 uncertain sequences",
        "8,888 non-functional sequences",
        "Largest component: 12,345 sequences",
    ]
    assert panels["threshold=reflected_fdr=by_q=0.05"]["title"]["subtitle"] == [
        "44 peaks",
        threshold_line.format("-0.300"),
        "100 functional sequences",
        "300 uncertain sequences",
        "200 non-functional sequences",
        "Largest component: 400 sequences",
    ]
    assert not any("uncertain" in line for line in panels["threshold=published_fdr=none"]["title"]["subtitle"])
    assert all("title" not in column for column in _grid(spec)["hconcat"])
    assert "Same selection" not in str(spec)


def test_a_row_with_unequal_line_counts_is_padded_so_its_plots_stay_level() -> None:
    payload = _payload()
    payload["panels"]["threshold=reflected_fdr=none"]["diagnostics"]["uncertain_sequence_count"] = 5
    spec = _render(payload).to_dict()
    left = _grid(spec)["hconcat"][0]["vconcat"][0]
    right = _grid(spec)["hconcat"][1]["vconcat"][0]
    assert len(left["title"]["subtitle"]) == len(right["title"]["subtitle"])
    assert left["title"]["subtitle"][-1].strip() == ""


def test_rendered_svg_has_the_scatter_axis_titles_and_no_q_value_axis() -> None:
    chart = _render()
    svg = ElementTree.fromstring(vlc.vegalite_to_svg(chart.to_dict()))
    origins = _square_panel_origins(svg)
    assert len(origins) == 4  # 2x2
    # Y axis title on the left column of each row.
    axes = [
        node
        for node in svg.iter()
        if node.tag.endswith("}g") and "role-axis" in node.attrib.get("class", "")
    ]
    axis_titles = [node.attrib.get("aria-label", "") for node in axes]
    assert (
        sum("X-axis titled 'Pooled fitness SE'" in title for title in axis_titles) == 2
    )
    assert (
        sum("Y-axis titled 'Fitness (WT = 0)'" in title for title in axis_titles) == 2
    )
    assert not any("q-value" in title or "# peaks" in title for title in axis_titles)


def _square_panel_origins(svg):
    origins = []

    def visit(node, x=0.0, y=0.0):
        translation = re.fullmatch(
            r"translate\(([-+0-9.eE]+),([-+0-9.eE]+)\)",
            node.attrib.get("transform", ""),
        )
        if translation:
            x += float(translation[1])
            y += float(translation[2])
        if (
            node.attrib.get("class") == "background"
            and node.attrib.get("d") == "M0,0h300v300h-300Z"
        ):
            origins.append((x, y))
        for child in node:
            visit(child, x, y)

    visit(svg)
    return origins


def _settings():
    return {
        "figures": {
            "rendering": {"font_size": 15, "fitness_tick_step": 0.1},
            "figures": {
                "peak_uncertainty": {
                    "panel_size": 300,
                    "fitness_domain": [-1.2, 1.4],
                    "standard_error_domain": [0.0, 0.28],
                    "standard_error_title": "Pooled fitness SE",
                    "fitness_axis_title": "Fitness (WT = 0)",
                    # As configured: a dashed rule with no text.
                    "threshold_dash": [5, 4],
                }
            },
        }
    }


def _scatter(cell):
    """The 300px scatter. The legend panel is that scatter above a legend chart."""
    if "vconcat" in cell:
        return cell["vconcat"][0]
    return cell


def _legend_marks(panel):
    # Legend marks sit at fixed pixel offsets in both directions; the threshold
    # label has a pixel x but takes its y from the fitness scale.
    return [
        layer
        for layer in panel["layer"]
        if layer.get("encoding", {}).get("x", {}).get("value") is not None
        and layer.get("encoding", {}).get("y", {}).get("value") is not None
    ]


def _legend_row(spec):
    """The legend chart under the grid: the second child of the top-level vconcat."""
    assert list(spec) and "vconcat" in spec and len(spec["vconcat"]) == 2
    return spec["vconcat"][1]


def test_one_legend_row_sits_centred_under_the_grid_and_no_panel_holds_it() -> None:
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), _settings(), "vanilla"
    ).to_dict()
    left_col, right_col = _grid(spec)["hconcat"]
    right = right_col["vconcat"][0]
    assert right["title"]["text"] == "Topographer"
    # Panel titles are the strict state labels; the first subtitle line is the peak count.
    for column, titles in (
        (left_col, ["Papkou", "Papkou-FDR"]),
        (right_col, ["Topographer", "Topographer-FDR"]),
    ):
        assert [cell["title"]["text"] for cell in column["vconcat"]] == titles
        for cell in column["vconcat"]:
            assert cell["title"]["subtitle"][0].endswith(" peaks")

    # The legend takes no panel width: none of the four panels carries a legend mark.
    for column in (left_col, right_col):
        for cell in column["vconcat"]:
            assert _legend_marks(cell) == []
    row = _legend_row(spec)
    marks = _legend_marks(row)
    points = [layer for layer in marks if layer["mark"]["type"] == "point"]
    texts = [layer for layer in marks if layer["mark"]["type"] == "text"]
    # The glyph repeats the plotted mark: the repository's red wild-type star (the peak
    # classes are keyed inside each panel; the colour bar is drawn from text and a gradient).
    from dubanevics2026topological.figures._charts import FIVE_POINT_STAR
    from dubanevics2026topological.figures.palette import WILD_TYPE_RED

    assert [layer["mark"]["filled"] for layer in points] == [True]
    assert [layer["mark"]["shape"] for layer in points] == [FIVE_POINT_STAR]
    assert [layer["mark"]["color"] for layer in points] == [WILD_TYPE_RED]
    assert [layer["mark"]["opacity"] for layer in points] == [1.0]
    labels = [layer["data"]["values"][0]["label"] for layer in texts]
    # The bar's bold title, its tick labels (the synthetic busiest hexagon holds one
    # sequence, so only 1), then the wild type.
    assert labels == ["Sequences", "1", "Wild type"]
    assert texts[0]["mark"]["fontWeight"] == "bold"
    bar = [layer for layer in row["layer"] if layer["mark"]["type"] == "rect"]
    assert len(bar) == 1 and bar[0]["mark"]["color"]["gradient"] == "linear"
    # The legend font is the title font size (the tick labels use the axis font size).
    font = right["title"]["fontSize"]
    assert {texts[0]["mark"]["fontSize"], texts[2]["mark"]["fontSize"]} == {font}
    # One horizontal row: every mark at one y, glyph left of its own label, left to right.
    # The title, the star and its label share one y; the bar's tick labels hang below it.
    row_marks = [layer for layer in marks if layer is not texts[1]]
    assert len({layer["encoding"]["y"]["value"] for layer in row_marks}) == 1
    assert texts[1]["encoding"]["y"]["value"] > row_marks[0]["encoding"]["y"]["value"]
    xs = [layer["encoding"]["x"]["value"] for layer in points]
    text_xs = [layer["encoding"]["x"]["value"] for layer in texts]
    assert xs[0] < text_xs[-1]  # the star stands left of its label
    assert text_xs[0] < text_xs[1] < xs[0]  # the bar block comes first
    # Centred under the grid's two plots (the row's origin is the first plot's left edge).
    settings = _settings()["figures"]["figures"]["peak_uncertainty"]
    grid_width = (
        2 * settings["panel_size"]
        + settings.get("panel_gap", 30)
        + settings.get("legend_axis_strip", 84)
    )
    last_end = text_xs[-1] + len("Wild type") * font * 0.6
    assert (text_xs[0] + last_end) / 2 == pytest.approx(grid_width / 2)

    # Peaks are filled black triangles on the topmost data layer.
    peak_layer = right["layer"][2]
    assert peak_layer["mark"]["shape"] == "triangle-up"
    assert peak_layer["mark"]["filled"] is True
    assert right["layer"][1]["mark"]["type"] == "rule"
    # The rule carries no text: the peaks follow it directly.
    assert right["layer"][2]["mark"]["type"] == "point"


def test_rendered_legend_row_stands_below_the_grid() -> None:
    chart = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), _settings(), "vanilla"
    )
    svg = ElementTree.fromstring(vlc.vegalite_to_svg(chart.to_dict()))
    origins = _square_panel_origins(svg)
    placed = _text_positions(svg)
    bottom = max(origin[1] for origin in origins) + 300
    for label in ("Sequences", "Wild type"):
        x, y = placed[label]
        assert y > bottom  # under the whole grid, not inside a panel
    assert placed["Sequences"][0] < placed["Wild type"][0]


def test_legend_text_follows_the_title_size_and_peak_glyphs_are_sized_triangles() -> (
    None
):
    settings = _settings()
    settings["figures"]["rendering"]["heading_font_size"] = 22
    settings["figures"]["figures"]["peak_uncertainty"]["peak_point_size"] = (
        40
    )
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), settings, "vanilla"
    ).to_dict()
    # Legend is in the top row, right panel
    right = _grid(spec)["hconcat"][1]["vconcat"][0]
    assert right["title"]["fontSize"] == 22
    texts = [
        layer
        for layer in _legend_marks(_legend_row(spec))
        if layer["mark"]["type"] == "text"
        and layer["data"]["values"][0]["label"] in ("Sequences", "Wild type")
    ]
    assert [layer["mark"]["fontSize"] for layer in texts] == [22, 22]
    assert len(texts) == 2


def test_peak_triangles_are_four_times_the_former_area_and_the_q_value_keys_are_gone() -> (
    None
):
    with (ROOT / "config/figures.toml").open("rb") as stream:
        table = tomllib.load(stream)["figures"][FIGURE_ID]
    # Altair size is an area: 112 = 4 x 28, twice the former linear size.
    assert table["peak_point_size"] == 4 * 28
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), _settings(), "vanilla"
    ).to_dict()
    # pick a right panel
    right = _grid(spec)["hconcat"][1]["vconcat"][0]
    # find the peak point layer (triangle-up, filled)
    peak_layer = next(
        (l for l in right.get("layer", []) if l.get("mark", {}).get("shape") == "triangle-up"),
        None,
    )
    assert peak_layer is not None
    assert peak_layer["mark"]["size"] == 112
    assert not {
        "count_tick_step",
        "q_axis_title",
        "count_axis_title",
        "decay_color",
        "decay_width",
        "legend_entry_gap",
    } & set(table)


def _threshold_text_layers(panel):
    return [
        layer
        for layer in panel.get("layer", [])
        if layer.get("mark", {}).get("type") == "text"
        and layer.get("encoding", {}).get("y", {}).get("field")
        == "functional_threshold"
    ]


def test_both_panels_draw_a_dashed_rule_with_no_text() -> None:
    settings = _settings()
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), settings, "vanilla"
    ).to_dict()
    panels = _cells(spec)
    for panel, expected in zip(panels, (-0.5, -0.25, -0.4, -0.3), strict=True):
        panel = _scatter(panel)
        rule = next(
            (l for l in panel["layer"] if l.get("mark", {}).get("type") == "rule"),
            None,
        )
        assert rule is not None
        assert rule["mark"]["strokeDash"] == [5, 4]
        assert rule["encoding"]["y"]["field"] == "functional_threshold"
        row_ds = spec["datasets"][rule["data"]["name"]][0]
        assert row_ds["functional_threshold"] == expected
        # Neither the Published nor the Candidate panel names the rule in text.
        assert _threshold_text_layers(panel) == []


def _text_positions(svg):
    """Absolute (x, y) of each text node of the rendered SVG, by its content."""
    found = {}

    def visit(node, x=0.0, y=0.0):
        translation = re.fullmatch(
            r"translate\(([-+0-9.eE]+),([-+0-9.eE]+)\)",
            node.attrib.get("transform", ""),
        )
        if translation:
            x += float(translation[1])
            y += float(translation[2])
        if node.tag.endswith("}text") and node.text:
            found[node.text] = (x, y)
        for child in node:
            visit(child, x, y)

    visit(svg)
    return found


def _svg_lines(svg) -> list[str]:
    """Every text element and every tspan (one subtitle line) of the SVG.

    Vega writes a multi-line title as one text element with a tspan per line, so a
    text node's joined string is the whole subtitle; the tspans are the lines.
    """
    return [
        "".join(node.itertext())
        for node in svg.iter()
        if node.tag.endswith("}text") or node.tag.endswith("}tspan")
    ]


def test_no_rule_is_labelled_in_the_rendered_figure() -> None:
    chart = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), _settings(), "vanilla"
    )
    svg = ElementTree.fromstring(vlc.vegalite_to_svg(chart.to_dict()))
    texts = _svg_lines(svg)
    # The rule carries no text; the subtitles still state the value.
    assert texts.count("Functional threshold") == 0
    subtitles = [
        text
        for text in texts
        if text and text.startswith("Papkou et al. (2023) · Functional threshold = ")
    ]
    assert len(subtitles) >= 2


def test_the_threshold_rule_is_dashed_and_unlabelled_in_the_figure_table() -> None:
    with (ROOT / "config/figures.toml").open("rb") as stream:
        figures_table = tomllib.load(stream)["figures"]
    table = figures_table[FIGURE_ID]
    assert "threshold_label_panels" not in table
    assert "threshold_label_below" not in table
    assert "threshold_label_font_size" not in table
    assert "threshold_label_padding" not in table
    # The legend is inside the plot, so the old reservation above it is gone.
    assert "legend_gap" not in table
    assert table["title_offset"] == 10
    assert table["legend_padding"] == 8
    # The repository-wide rule: threshold = dashed.
    assert table["threshold_dash"] == [5, 4]
    assert figures_table["tree_comparison"]["threshold_label_padding"] == 8


def _axes(spec):
    """Every (panel, layer index, channel, axis) the Vega-Lite spec declares (supports 2x2 vconcat)."""
    panels = _panels_of(spec)
    return [
        (i, j, channel, layer["encoding"][channel]["axis"])
        for i, panel in enumerate(panels)
        for j, layer in enumerate(panel.get("layer", []))
        for channel in ("x", "y")
        if isinstance(layer.get("encoding", {}).get(channel, {}).get("axis"), dict)
    ]


def test_points_outside_the_configured_domains_are_counted(caplog) -> None:
    payload = _payload()
    extra = pl.DataFrame(
        {
            "dna_sequence": ["low", "wide", "lower", "upper"],
            "aa_sequence": ["L", "W", "A", "B"],
            "raw_fitness": [-2.0, 0.0, -1.2, 1.4],
            "standard_error": [0.1, 0.9, 0.0, 0.28],
            "is_peak": [False, False, False, False],
        }
    )
    for variant in ("threshold=published_fdr=none", "threshold=published_fdr=by_q=0.05"):
        panel = payload["panels"][variant]
        payload["panels"][variant] = {**panel, "scatter": pl.concat([panel["scatter"], extra])}
    with caplog.at_level("WARNING"):
        _render(payload)
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    counts = (
        "1 point outside the configured fitness domain "
        "[-1.2, 1.4], 1 point outside the configured SE domain [0.0, 0.28]"
    )
    assert warnings == [
        f"Papkou graph / Nominal: {counts}",
        f"Papkou graph / BY q = 0.05: {counts}",
    ]


def test_exported_spec_keeps_titles_and_axis_labels() -> None:
    """Titles and tick labels stay on when the axis domain line is off.

    A bare ``Arial`` face also drops every glyph from the PNG, so the export
    font has to name a fallback.
    """
    with (ROOT / "config/figures.toml").open("rb") as stream:
        table = tomllib.load(stream)["figures"][FIGURE_ID]
    settings = _settings()
    settings["figures"]["figures"][FIGURE_ID] = {
        **settings["figures"]["figures"][FIGURE_ID],
        **table,
    }
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), settings, "vanilla"
    ).to_dict()
    font = spec["config"]["font"]
    assert isinstance(font, str) and "," in font
    assert all("title" not in column for column in _grid(spec)["hconcat"])
    top_left = _grid(spec)["hconcat"][0]["vconcat"][0]
    assert top_left["title"]["text"] == "Papkou"
    assert top_left["title"]["subtitle"]
    bottom_left = _scatter(_grid(spec)["hconcat"][0]["vconcat"][1])
    axes = {
        channel: layer["encoding"][channel]["axis"]
        for layer in bottom_left["layer"]
        for channel in ("x", "y")
        if isinstance(layer.get("encoding", {}).get(channel, {}).get("axis"), dict)
        and layer["encoding"][channel]["axis"].get("title")
    }
    assert axes["x"]["title"] == "Pooled fitness SE"
    assert axes["y"]["title"] == "Fitness (WT = 0)"
    for axis in axes.values():
        assert axis["domain"] is False
        assert axis["ticks"] is True
        assert axis.get("labels") is not False
    legend_text = [
        layer
        for layer in _legend_marks(_legend_row(spec))
        if layer["mark"]["type"] == "text"
    ]
    assert [layer["encoding"]["text"]["field"] for layer in legend_text] == [
        "label",
        "label",
        "label",
    ]


def test_no_grid_is_drawn_on_either_axis_only_ticks_and_labels() -> None:
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), _settings(), "vanilla"
    ).to_dict()
    # Nothing turns a grid on: the chart-wide default is off, and so is every
    # axis a layer declares (Vega-Lite merges layers' axes, and a layer that left
    # ``grid`` unset would fall back to the default of the data type).
    assert spec["config"]["axis"]["grid"] is False
    axes = _axes(spec)
    assert axes
    assert all(axis["grid"] is False for *_, axis in axes)
    svg = vlc.vegalite_to_svg(spec)
    assert "role-axis-grid" not in svg
    # What remains of the axes are their ticks, tick labels, titles and baselines.
    for role in ("role-axis-tick", "role-axis-label", "role-axis-title"):
        assert role in svg


def test_the_grid_switch_is_the_one_config_key_and_reaches_every_axis() -> None:
    with (ROOT / "config/figures.toml").open("rb") as stream:
        assert tomllib.load(stream)["figures"][FIGURE_ID]["grid"] is False
    settings = _settings()
    settings["figures"]["figures"][FIGURE_ID]["grid"] = True
    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), settings, "vanilla"
    ).to_dict()
    # The key is not decorative: switching it on turns the grid on everywhere, so
    # no axis carries a hard-coded value that would override the config.
    assert spec["config"]["axis"]["grid"] is True
    assert all(axis["grid"] is True for *_, axis in _axes(spec))
    assert "role-axis-grid" in vlc.vegalite_to_svg(spec)


def test_the_wild_type_is_the_repository_star_on_top_of_all_panels() -> None:
    from dubanevics2026topological.figures._charts import FIVE_POINT_STAR
    from dubanevics2026topological.figures.palette import WILD_TYPE_RED

    spec = figures.render_payload(
        figures.get_spec(FIGURE_ID), _payload(), _settings(), "vanilla"
    ).to_dict()
    for panel in _panels_of(spec):
        star = panel["layer"][-1]  # the topmost layer of the scatter
        assert star["mark"]["shape"] == FIVE_POINT_STAR
        assert star["mark"]["color"] == WILD_TYPE_RED
        assert star["mark"]["size"] == 200
        assert star["mark"]["filled"] is True
        assert star["transform"] == [{"filter": 'datum.dna_sequence == "wt"'}]
        assert star["encoding"]["x"]["field"] == "standard_error"
        assert star["encoding"]["y"]["field"] == "raw_fitness"
        # The density is one hexagon layer on the star's scales. The triangle layer leaves
        # the wild type out: it is drawn once, as the star.
        images = [
            layer
            for layer in panel["layer"]
            if layer.get("mark", {}).get("shape") == HEXAGON_PATH
        ]
        assert len(images) == 1
        assert images[0]["encoding"]["x"]["scale"]["domain"] == (
            star["encoding"]["x"]["scale"]["domain"]
        )
        assert images[0]["encoding"]["y"]["scale"]["domain"] == (
            star["encoding"]["y"]["scale"]["domain"]
        )
        others = [
            layer
            for layer in panel["layer"][:-1]
            if layer.get("transform")
            and layer["encoding"].get("x", {}).get("field") == "standard_error"
        ]
        # The black triangles and the stop crosses (no synonymous flag here).
        assert len(others) == 2
        assert [layer["mark"]["shape"] for layer in others] == [
            "triangle-up", CROSS_SHAPE
        ]
        for layer in others:
            assert 'datum.dna_sequence != "wt"' in layer["transform"][0]["filter"]
            assert "datum.is_peak == true" in layer["transform"][0]["filter"]


def test_a_payload_without_the_wild_type_sequence_draws_no_star() -> None:
    payload = _payload()
    for panel in payload["panels"].values():
        panel["diagnostics"] = {
            key: value
            for key, value in panel["diagnostics"].items()
            if key != "wild_type_sequence"
        }
    spec = _render(payload).to_dict()
    for panel in _panels_of(spec):
        assert not any(
            "dna_sequence ==" in str(layer.get("transform")) for layer in panel["layer"]
        )


def test_shared_axis_ranges_come_from_the_figure_table() -> None:
    payload = _payload()
    for panel in payload["panels"].values():
        panel["scatter"] = panel["scatter"].with_columns(
            standard_error=pl.Series([0.001, 0.5, 0.3])
        )
    spec = _render(payload).to_dict()
    for panel in _panels_of(spec):
        x_low, x_high = panel["layer"][0]["encoding"]["x"]["scale"]["domain"]
        y_low, y_high = panel["layer"][0]["encoding"]["y"]["scale"]["domain"]
        assert [x_low, x_high] == [0.0, 0.28]
        assert [y_low, y_high] == [-1.2, 1.4]
        assert panel["layer"][0]["encoding"]["x"]["axis"]["domain"] is False
        assert panel["layer"][0]["encoding"]["y"]["axis"]["ticks"] is True


def test_the_shipped_x_title_is_pooled_fitness_se() -> None:
    config = tomllib.loads((ROOT / "config/figures.toml").read_text())
    table = config["figures"][FIGURE_ID]
    assert table["standard_error_title"] == "Pooled fitness SE"
    assert table["standard_error_domain"] == [-0.006, 0.126]



def test_the_candidate_by_subtitle_reaches_the_rendered_svg() -> None:
    payload = _payload()
    diagnostics = payload["panels"]["threshold=reflected_fdr=by_q=0.05"]["diagnostics"]
    diagnostics.update({"threshold": -0.253159, "peak_count": 0})
    svg = ElementTree.fromstring(vlc.vegalite_to_svg(_render(payload).to_dict()))
    text = _svg_lines(svg)
    assert any("Functional threshold = -0.253" in item for item in text)
    assert any(item == "0 peaks" for item in text)


def test_the_payload_is_required_and_the_error_names_the_stage() -> None:
    from dubanevics2026topological.results import MissingProductError

    with pytest.raises(MissingProductError, match="peak-panels-product"):
        figures.compose_payload(figures.get_spec(FIGURE_ID), {}, {})
    with pytest.raises(MissingProductError, match="peak-panels-product"):
        figures.compose_payload(
            figures.get_spec(FIGURE_ID), {"saved_figure_inputs": {}}, {}
        )


def test_compose_hands_the_saved_panels_to_the_figure_unchanged() -> None:
    panels = _panels()
    payload = figures.compose_payload(
        figures.get_spec(FIGURE_ID), {"saved_figure_inputs": {"peak_panels": panels}}, {}
    )
    assert payload == {"panels": panels}


def test_every_printed_number_comes_from_the_panel_diagnostics_not_the_scatter() -> None:
    # The scatter has three rows and one peak in every panel; the printed counts are the
    # product's, so none of them can come from counting the table.
    spec = _render().to_dict()
    text = str(spec)
    for number in ("1,111", "2,222", "3,333", "12,345", "8,888", "7,777"):
        assert number in text


def _y_axes(panel):
    return [
        layer["encoding"]["y"]["axis"]
        for layer in panel["layer"]
        if isinstance(layer.get("encoding", {}).get("y", {}).get("axis"), dict)
    ]


def test_fitness_axis_has_three_ticks_and_each_panels_own_threshold_tick() -> None:
    spec = _render().to_dict()
    expected_left = [[-1.2, -0.5, 0.0, 1.4], [-1.2, -0.4, 0.0, 1.4]]
    expected_right = [[-0.25], [-0.3]]
    cells = _cells(spec)
    for row, left_values, right_values in zip(
        (cells[:2], cells[2:]), expected_left, expected_right, strict=True
    ):
        left, right = (_scatter(cell) for cell in row)
        # Left column: minimum, the panel's own threshold, 0 and maximum, on every layer's axis.
        left_axes = _y_axes(left)
        assert left_axes
        for axis in left_axes:
            assert axis["values"] == left_values
            assert axis["title"] == "Fitness (WT = 0)"
            assert "'.3f'" in axis["labelExpr"] and "'.1f'" in axis["labelExpr"]
        # Right column: only its own threshold, three decimals, no axis title.
        right_axes = _y_axes(right)
        assert right_axes
        for axis in right_axes:
            assert axis["values"] == right_values
            assert axis["labels"] is True
            assert axis["title"] is None
            assert repr(right_values[0]) in axis["labelExpr"]
        assert _grid(spec)["resolve"]["axis"]["y"] == "independent"


def test_the_rendered_axes_show_three_decimal_threshold_ticks() -> None:
    svg = ElementTree.fromstring(vlc.vegalite_to_svg(_render().to_dict()))
    labels = ["".join(node.itertext()) for node in svg.iter() if node.tag.endswith("}text")]
    for tick in ("0.500", "0.250", "0.400", "0.300"):
        assert any(text.endswith(tick) for text in labels), tick
    # The regular ticks keep one decimal.
    assert "1.4" in labels and "0.0" in labels


def _main_render(payload=None, settings=None):
    from dubanevics2026topological.figures.peak_uncertainty import (
        build_peak_uncertainty_figure,
    )

    return build_peak_uncertainty_figure(
        payload or _payload(), settings or _settings(), headings=False
    )


def _texts(node) -> list:
    """Every text-mark value and every title text or subtitle line under a spec node."""
    found: list = []
    if isinstance(node, dict):
        title = node.get("title")
        if isinstance(title, dict):
            found.append(title.get("text"))
            found.extend(title.get("subtitle", []))
        data = node.get("data")
        if node.get("mark", {}).get("type") == "text" and isinstance(data, dict):
            found.extend(next(iter(row.values())) for row in data.get("values", []))
        for value in node.values():
            found.extend(_texts(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_texts(value))
    return found


def _with_counts(on: bool):
    settings = _settings()
    settings["figures"]["figures"]["peak_uncertainty"]["main_render_panel_counts"] = on
    return settings


def test_main_render_has_centred_column_headers_row_labels_letters_and_no_count_lines() -> None:
    spec = _main_render().to_dict()
    cells = _cells(spec)
    # Column headers above the top row only; the bottom row has no title at all.
    assert [cell.get("title", {}).get("text") for cell in cells] == [
        "Papkou graph", "Topographer graph", None, None,
    ]
    # Each header is centred over its column's plot area.
    assert [cell["title"]["anchor"] for cell in cells[:2]] == ["middle", "middle"]
    # No count lines, no threshold line, no panel heading.
    assert all(not cell.get("title", {}).get("subtitle") for cell in cells)
    everything = _texts(spec)
    for heading in ("Papkou", "Papkou-FDR", "Topographer", "Topographer-FDR"):
        assert heading not in everything
    assert not any("sequences" in str(t) for t in everything)
    # Each panel's top-right key carries its peak count (no count lines).
    counts = [
        [t for t in _texts(cell) if str(t).startswith("peaks (")] for cell in cells
    ]
    assert counts == [["peaks (11)"], ["peaks (22)"], ["peaks (33)"], ["peaks (44)"]]
    # Row labels on the left column only, derived from the diagnostics (q is not hard-coded).
    assert [t for t in everything if "FDR" in str(t)] == ["No FDR", "FDR (BY, q = 0.05)"]
    # Letters in reading order: A top-left, B top-right, C bottom-left, D bottom-right.
    assert [
        [t for t in _texts(cell) if str(t).isupper() and len(str(t)) == 1] for cell in cells
    ] == [["A"], ["B"], ["C"], ["D"]]


def test_main_render_letters_are_27px_and_line_up_with_the_fitness_axis_title() -> None:
    spec = _main_render().to_dict()
    marks = []
    for cell in _cells(spec):
        layers = [
            layer for layer in cell["layer"]
            if layer.get("mark", {}).get("type") == "text"
            and layer["mark"].get("fontWeight") == "bold"
            and layer.get("encoding", {}).get("text", {}).get("field") == "letter"
        ]
        assert len(layers) == 1
        marks.append(layers[0]["mark"])
    assert all(m["fontSize"] == 27 and m["align"] == "left" for m in marks)
    # One dx for all four: the y-axis title is pinned at one x, and the letters start at its edge.
    assert {m["dx"] for m in marks} == {-64 - 0.95 * 15}
    assert spec["config"]["axisLeft"]["titleX"] == -64
    # The row label stays further left than the letters.
    row_label = next(
        layer for layer in _cells(spec)[0]["layer"]
        if layer.get("mark", {}).get("angle") == 270
    )
    assert row_label["encoding"]["x"]["value"] < marks[0]["dx"]


def test_the_count_lines_come_back_with_the_one_config_switch() -> None:
    cells = _cells(_main_render(settings=_with_counts(True)).to_dict())
    assert cells[2]["title"]["subtitle"] == [
        "33 peaks",
        "7,777 functional sequences",
        "99 uncertain sequences",
        "8,888 non-functional sequences",
        "Largest component: 12,345 sequences",
    ]
    assert not any(
        "Functional threshold" in line for cell in cells for line in cell["title"]["subtitle"]
    )
    assert not any("uncertain" in line for line in cells[0]["title"]["subtitle"])


def test_the_main_render_rows_close_up_without_the_count_lines() -> None:
    def row_gap(spec):
        return _grid(spec)["hconcat"][0]["spacing"]

    shipped = tomllib.loads((ROOT / "config/figures.toml").read_text(encoding="utf-8"))
    table = shipped["figures"][FIGURE_ID]
    assert table["main_render_panel_counts"] is False
    settings = _settings()
    settings["figures"]["figures"][FIGURE_ID].update(
        main_render_panel_counts=False, main_row_gap=table["main_row_gap"]
    )
    closed = _main_render(settings=settings).to_dict()
    settings["figures"]["figures"][FIGURE_ID]["main_render_panel_counts"] = True
    open_ = _main_render(settings=settings).to_dict()
    twin = _render(settings=settings).to_dict()
    assert row_gap(closed) == table["main_row_gap"] < table["panel_gap"]
    assert row_gap(open_) == row_gap(twin) == 30


def test_the_titled_twin_keeps_its_left_aligned_headings_and_subtitles() -> None:
    cells = _cells(_render().to_dict())
    assert all(cell["title"]["anchor"] == "start" for cell in cells)
    assert all(len(cell["title"]["subtitle"]) >= 5 for cell in cells)
    assert "axisLeft" not in _render().to_dict()["config"]


def test_main_render_row_label_follows_the_diagnostics_q() -> None:
    payload = _payload()
    for variant in PANEL_GRID[1]:
        payload["panels"][variant]["diagnostics"]["fdr_q"] = 0.1
    assert "FDR (BY, q = 0.1)" in _texts(_main_render(payload).to_dict())


def test_titled_twin_keeps_the_panel_headings_and_has_no_letters() -> None:
    texts = _texts(_render().to_dict())
    for heading in ("Papkou", "Papkou-FDR", "Topographer", "Topographer-FDR"):
        assert heading in texts
    assert any("Functional threshold" in str(t) for t in texts)
    assert not [t for t in texts if isinstance(t, str) and t.isupper() and len(t) == 1]
    assert "No FDR" not in texts


def test_both_renders_compile_to_png() -> None:
    for chart in (_main_render(), _render()):
        assert vlc.vegalite_to_png(chart.to_dict())[:8] == b"\x89PNG\r\n\x1a\n"


# -- peak classes: stop-codon and synonymous peaks, and the per-panel key ------------

STOP_COLOR = "#a50f15"  # STOP_CODON_CRIMSON
SYNONYMOUS_COLOR = "#00897b"  # SYNONYMOUS_TEAL
BLACK = "#111111"
# Vega-Lite's own path for ``shape="x"``, the persistence diagrams' stop cross.
CROSS_SHAPE = "M-1,-1L1,1M-1,1L1,-1"


def _class_panel(index: int, variant: str, *, flag: bool = True, many: int = 0) -> dict:
    """A panel with one peak of each class: plain, synonymous, stop, and both.

    ``many`` extra synonymous peaks make a count with a thousands separator. The wild type's
    amino-acid sequence is ``WT``; ``same_aa_as_wt`` has it but is not flagged synonymous.
    """
    names = ["plain", "syn", "stop", "both", "same_aa_as_wt"]
    aa = ["A", "B", "C*", "D^", "WT"]
    syn = [False, True, False, True, False]
    names += [f"extra_{i}" for i in range(many)]
    aa += ["E"] * many
    syn += [True] * many
    n = len(names)
    columns = {
        "dna_sequence": ["wt", *names, "valley"],
        "aa_sequence": ["WT", *aa, "V"],
        "raw_fitness": [0.0, *[0.1 * (index + 1)] * n, -0.2],
        "standard_error": [0.06, *[0.04] * n, 0.08],
        "is_peak": [False, *[True] * n, False],
    }
    if flag:
        columns["is_synonymous"] = [None, *syn, None]
    scatter = pl.DataFrame(columns)
    peak_count = n
    return {
        "scatter": scatter,
        "diagnostics": {
            **VALUES[variant],
            "peak_count": peak_count,
            "wild_type_sequence": "wt",
            "variant": variant,
        },
    }


def _class_payload(**kwargs) -> dict:
    panels = {}
    for index, variant in enumerate(PANEL_VARIANTS):
        panels[variant] = _class_panel(
            index, variant, many=1234 if index == 0 else 0, **kwargs
        )
    return {"panels": panels}


def _js_filter(expression: str, row: dict) -> bool:
    """Evaluate a Vega filter made of ``datum.f == / != value``, ``&&`` and booleans."""

    class Datum(dict):
        __getattr__ = dict.get

    python = (
        expression.replace("&&", " and ").replace("true", "True").replace("datum.", "d.")
    )
    return bool(eval(python, {"d": Datum(row)}))  # noqa: S307


def _peak_layers(cell: dict) -> list[dict]:
    """Black triangles, teal triangles and crimson crosses, in drawing order."""
    return [
        layer
        for layer in cell["layer"]
        if layer.get("transform")
        and "datum.is_peak == true" in layer["transform"][0]["filter"]
    ]


def _selected(spec: dict, layer: dict) -> set[str]:
    rows = spec["datasets"][layer["data"]["name"]]
    expression = layer["transform"][0]["filter"]
    return {row["dna_sequence"] for row in rows if _js_filter(expression, row)}


@pytest.mark.parametrize("main", [True, False])
def test_peaks_are_black_and_teal_triangles_then_crosses_in_that_draw_order(main: bool) -> None:
    payload = _class_payload()
    spec = (_main_render(payload) if main else _render(payload)).to_dict()
    for cell in _cells(spec):
        layers = _peak_layers(cell)
        assert [layer["mark"]["shape"] for layer in layers] == [
            "triangle-up",
            "triangle-up",
            CROSS_SHAPE,
        ]
        assert [layer["mark"]["color"] for layer in layers] == [
            BLACK,
            SYNONYMOUS_COLOR,
            STOP_COLOR,
        ]
        triangles, teal_triangles, crosses = layers
        # Filled triangles; the cross is a stroke with no interior.
        assert triangles["mark"]["filled"] is True and teal_triangles["mark"]["filled"] is True
        assert crosses["mark"]["filled"] is False
        black, teal, crimson = (_selected(spec, layer) for layer in layers)
        assert "wt" not in black | teal | crimson
        # Black triangles: ordinary peaks (no synonymous flag), including the one whose amino
        # acids equal the wild type's. Teal triangles: every flagged peak, with or without a stop.
        # Crosses: any stop symbol, over the peak's own marker (overlap with synonymous).
        assert {"plain", "stop", "same_aa_as_wt"} <= black
        assert not any(n.startswith("extra_") for n in black)
        assert {"syn", "both"} <= teal and not teal & {"plain", "stop", "same_aa_as_wt"}
        assert crimson == {"stop", "both"}
        # Each peak has exactly one base marker; the cross is drawn on top of it.
        assert not black & teal
        assert crimson <= black | teal
        order = cell["layer"].index
        assert order(triangles) < order(teal_triangles) < order(crosses)


def test_peak_markers_use_the_diagrams_opacity_and_the_cross_the_triangles_area() -> None:
    from dubanevics2026topological.figures._charts import marker_config, tree_marker_size

    settings = _settings()
    settings["figures"]["rendering"].update(
        stop_codon_tree_opacity=0.7, stop_codon_tree_size=70, stop_codon_stroke_width=0.5
    )
    settings["figures"]["figures"]["peak_uncertainty"]["peak_point_size"] = 112
    rendering = {**settings["figures"]["rendering"], **settings["figures"]["figures"]["peak_uncertainty"]}
    marker = marker_config(rendering, "stop_codon", default_shape="x")
    spec = _render(_class_payload(), settings).to_dict()
    triangle, teal, cross = (layer["mark"] for layer in _peak_layers(_cells(spec)[0]))
    assert cross["shape"] == marker.shape == CROSS_SHAPE and cross["color"] == marker.color
    # Figure 5's translucency on every peak marker; no white halo layer.
    opacity = rendering["stop_codon_tree_opacity"]
    assert triangle["opacity"] == teal["opacity"] == cross["opacity"] == opacity < 1.0
    # On the diagrams the cross has the marker's own area (one tree_marker_size); here the triangle's.
    assert triangle["size"] == teal["size"] == cross["size"] == rendering["peak_point_size"]
    linear = (rendering["peak_point_size"] / tree_marker_size(rendering)) ** 0.5
    assert cross["strokeWidth"] == pytest.approx(rendering["stop_codon_stroke_width"] * linear)
    assert cross["filled"] is False


def test_synonymous_is_the_leaves_flag_not_equality_with_the_wild_type() -> None:
    spec = _render(_class_payload()).to_dict()
    teal = _selected(spec, _peak_layers(_cells(spec)[1])[1])
    # A peak whose amino acids equal the wild type's is not synonymous without the flag;
    # a flagged peak is, whatever its amino acids.
    assert "same_aa_as_wt" not in teal and "syn" in teal


def test_without_the_leaves_flag_only_stop_codons_are_marked_and_keyed() -> None:
    spec = _render(_class_payload(flag=False)).to_dict()
    for cell in _cells(spec):
        assert [layer["mark"]["shape"] for layer in _peak_layers(cell)] == [
            "triangle-up",
            CROSS_SHAPE,
        ]
        assert [layer["mark"]["color"] for layer in _peak_layers(cell)] == [
            BLACK,
            STOP_COLOR,
        ]
        labels = [t for t in _texts(cell) if "(" in str(t)]
        assert not any(str(t).startswith("synonymous") for t in labels)
        assert any(str(t).startswith("≥1 stop") for t in labels)


@pytest.mark.parametrize("main", [True, False])
def test_every_panel_keys_its_own_counts_top_right(main: bool) -> None:
    payload = _class_payload()
    settings = _settings()
    settings["figures"]["rendering"]["persistence_legend_font_size"] = 14
    spec = (
        _main_render(payload, settings) if main else _render(payload, settings)
    ).to_dict()
    expected = {}
    for variant in PANEL_VARIANTS:
        scatter = payload["panels"][variant]["scatter"]
        peaks = scatter.filter(pl.col("is_peak"))
        stops = sum(any(c in aa for c in "*%^&") for aa in peaks["aa_sequence"])
        synonymous = int(peaks["is_synonymous"].sum())
        expected[variant] = [
            f"peaks ({peaks.height:,})",
            f"synonymous ({synonymous:,})",
            f"≥1 stop ({stops:,})",
        ]
    assert any("," in label for labels in expected.values() for label in labels)
    for variant, cell in zip(
        [v for row in PANEL_GRID for v in row], _cells(spec), strict=True
    ):
        marks = [
            layer["mark"]
            for layer in cell["layer"]
            if layer["mark"].get("type") == "text"
            and "x" in layer["mark"]
            and "y" in layer["mark"]
        ]
        glyphs, labels = marks[0::2], marks[1::2]
        assert [m["text"] for m in labels] == expected[variant]
        # Key glyphs: the persistence key's triangle, circle (deliberately not the plotted
        # teal triangle) and cross.
        assert [m["text"] for m in glyphs] == ["▲", "●", "×"]
        assert [m["color"] for m in glyphs] == [BLACK, SYNONYMOUS_COLOR, STOP_COLOR]
        # The persistence key's font size, one entry per line, block in the top right.
        assert {m["fontSize"] for m in marks} == {14}
        ys = [m["y"] for m in glyphs]
        assert ys == pytest.approx([8 + 7, 8 + 7 + 18, 8 + 7 + 36])
        assert glyphs[0]["x"] == glyphs[1]["x"] == glyphs[2]["x"]
        assert labels[0]["x"] == glyphs[0]["x"] + 14
        from dubanevics2026topological.figures._charts import _arial_text_width

        widest = max(_arial_text_width(m["text"], 14) for m in labels)
        assert glyphs[0]["x"] + 14 + widest == pytest.approx(300 - 8, abs=1)


def test_the_twin_keeps_its_subtitle_peak_count_beside_the_key() -> None:
    cells = _cells(_render(_class_payload()).to_dict())
    assert cells[0]["title"]["subtitle"][0] == "1,239 peaks"
    assert "peaks (1,239)" in _texts(cells[0])


def test_the_key_uses_the_persistence_colours_from_the_palette() -> None:
    from dubanevics2026topological.figures.palette import (
        STOP_CODON_CRIMSON,
        SYNONYMOUS_TEAL,
    )

    assert (STOP_CODON_CRIMSON, SYNONYMOUS_TEAL) == (STOP_COLOR, SYNONYMOUS_COLOR)


def test_the_stop_symbols_are_the_annotations_stop_symbols() -> None:
    from dubanevics2026topological.analysis.biological_annotations import (
        STOP_CODON_SYMBOLS,
    )
    from dubanevics2026topological.figures.peak_uncertainty import STOP_SYMBOLS

    assert set(STOP_SYMBOLS) == set(STOP_CODON_SYMBOLS)


def test_a_scatter_flagged_by_the_panel_loader_colours_and_keys_like_the_leaves_flag() -> None:
    """The loader's flag is Boolean with no nulls (non-peaks False); the figure reads it the same."""
    from dubanevics2026topological.build.peak_panels import with_synonymous_flag

    unflagged = _class_payload(flag=False)
    flagged = _class_payload()
    for variant in PANEL_VARIANTS:
        reference = flagged["panels"][variant]["scatter"]
        leaves = reference.filter(pl.col("is_peak")).select(
            pl.col("dna_sequence").alias("peak_dna_sequence"), "is_synonymous"
        )
        scatter = with_synonymous_flag(unflagged["panels"][variant]["scatter"], leaves)
        assert scatter["is_synonymous"].null_count() == 0
        unflagged["panels"][variant]["scatter"] = scatter
    assert _render(unflagged).to_dict() == _render(flagged).to_dict()
