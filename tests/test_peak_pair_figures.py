"""Peak-pair figures: registry, config, matrices, labels and the scatter."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from peak_pair_toy import toy_tree

from dubanevics2026topological import build
from dubanevics2026topological.analysis.peak_pair_distances import (
    peak_pair_distances,
    peak_pair_mantel_table,
)
from dubanevics2026topological.figures import registry
from dubanevics2026topological.figures.peak_pair_figures import (
    COMBINED_ID,
    COMPARISONS,
    DIRECT_VIA_ID,
    MATRICES_ID,
    SCATTER_ID,
    build_peak_pair_direct_via_saddle_figure,
    build_peak_pair_distances_combined_figure,
    build_peak_pair_hamming_fitness_scatter_figure,
    build_peak_pair_matrices_figure,
    diagonal_summary,
    difference_histograms,
    direct_via_cells,
    fitness_ticks,
    jittered,
    legend_counts,
    legend_ticks,
    matrix_cells,
    padded_range,
    peak_labels,
    peak_order,
    scatter_points,
)

IDS = (MATRICES_ID, SCATTER_ID, DIRECT_VIA_ID)
FIGURES = tomllib.loads((Path(build.ROOT) / "config/figures.toml").read_text("utf-8"))


@pytest.fixture
def payload() -> dict:
    pairs = peak_pair_distances(*toy_tree())
    return {
        "pairs": pairs,
        "mantel": peak_pair_mantel_table(pairs, permutations=19, seed=1),
    }


def _settings(figure_id: str, **overrides) -> dict:
    table = {**FIGURES["figures"][figure_id], **overrides}
    return {
        "figures": {"rendering": FIGURES["rendering"], "figures": {figure_id: table}}
    }


@pytest.mark.parametrize("figure_id", IDS)
def test_registry_and_config(figure_id: str) -> None:
    spec = registry.get_spec(figure_id)
    assert spec.default is False
    assert spec.inputs == frozenset({"peak_pair_distances"})
    assert spec.variants == frozenset({"vanilla"})
    assert spec.config_table == figure_id
    assert figure_id in FIGURES["figures"]
    assert registry.renderer_file(spec) == "peak_pair_figures.py"
    assert figure_id in build.NON_CANDIDATE_FIGURE_IDS


def test_config_values() -> None:
    matrices = FIGURES["figures"][MATRICES_ID]
    assert matrices["label_mode"] == "amino_acid"
    scatter = FIGURES["figures"][SCATTER_ID]
    assert scatter["jitter"] == 0.15
    assert isinstance(scatter["jitter_seed"], int)


def test_peak_order_and_labels_toy(payload) -> None:
    order = peak_order(payload["pairs"])
    assert order == ["GCTAAA", "GCCAAA", "GCTGAA", "TCTGAC"]
    assert peak_labels(order, "dna") == order
    assert peak_labels(order, "amino_acid") == [
        "AK",
        "AK",
        "AE",
        "SD",
    ]  # collision kept
    assert peak_labels(order, "both")[0] == "GCTAAA AK"
    with pytest.raises(ValueError, match="label_mode"):
        peak_labels(order, "nope")


def test_stop_codons_use_existing_characters() -> None:
    assert peak_labels(["TAATAGTGA"], "amino_acid") == ["%^&"]


def test_matrix_cells_triangles_and_diagonal(payload) -> None:
    cells = matrix_cells(
        payload["pairs"], "nucleotide_direct_hamming", "nucleotide_via_saddle_hamming"
    )
    assert cells.height == 4 + 2 * 6
    assert cells.filter(pl.col("triangle") == "diagonal")["value"].to_list() == [0] * 4
    lookup = {(r["row"], r["column"]): r["value"] for r in cells.iter_rows(named=True)}
    # pair (A, D) = positions (0, 3): direct Hamming 3 below, via saddle 5 above.
    assert lookup[(3, 0)] == 3
    assert lookup[(0, 3)] == 5


@pytest.mark.parametrize("mode", ["amino_acid", "dna", "both"])
def test_matrices_render_in_each_label_mode(payload, mode: str) -> None:
    chart = build_peak_pair_matrices_figure(
        payload, _settings(MATRICES_ID, label_mode=mode)
    )
    spec = chart.to_dict()
    assert len(spec["hconcat"]) == 3
    text = json.dumps(spec)
    first = peak_labels(peak_order(payload["pairs"]), mode)[0]
    assert first in text


def test_scatter_points_and_jitter(payload) -> None:
    pairs = payload["pairs"]
    points = scatter_points(pairs, "direct", "nucleotide", 0.15, 7)
    assert points.height == pairs.height
    assert (points["hamming"] - points["hamming_exact"]).abs().max() <= 0.15
    assert (points["hamming"] != points["hamming_exact"]).any()
    again = scatter_points(pairs, "direct", "nucleotide", 0.15, 7)
    assert points["hamming"].to_list() == again["hamming"].to_list()
    other = scatter_points(pairs, "direct", "nucleotide", 0.15, 8)
    assert points["hamming"].to_list() != other["hamming"].to_list()
    assert np.array_equal(jittered([1, 2], 0.15, 3), jittered([1, 2], 0.15, 3))
    diff = scatter_points(pairs, "via_minus_direct", "nucleotide", 0.0, 7)
    assert diff["hamming_exact"].to_list() == [1, 2, 2, 2, 2, 4]


PAIR_ROWS = 6


def _finite_mantel(payload: dict) -> pl.DataFrame:
    """The Mantel table with finite, distinct statistics per (comparison, alphabet)."""
    mantel = payload["mantel"]
    count = mantel.height
    return mantel.with_columns(
        pl.Series("spearman_rho", [0.1 * (i + 1) - 0.05 for i in range(count)]),
        pl.Series("mantel_p", [0.0125 * (i + 1) for i in range(count)]),
    )


ALPHABETS = ("nucleotide", "amino_acid")
NOUNS = {"nucleotide": "nucleotides", "amino_acid": "amino acids"}


def _grid(chart) -> list[list[dict]]:
    """The 2 x 3 panel specs, row by row."""
    return [row["hconcat"] for row in chart.to_dict()["vconcat"]]


def _hamming_columns(pairs: pl.DataFrame, comparison: str, alphabet: str) -> list:
    direct = pairs[f"{alphabet}_direct_hamming"]
    via = pairs[f"{alphabet}_via_saddle_hamming"]
    return {"direct": direct, "via_saddle": via, "via_minus_direct": via - direct}[
        comparison
    ].to_list()


def _fitness_column(pairs: pl.DataFrame, comparison: str) -> list:
    direct = pairs["direct_fitness_difference"]
    via = pairs["via_saddle_fitness_distance"]
    return {"direct": direct, "via_saddle": via, "via_minus_direct": via - direct}[
        comparison
    ].to_list()


def test_scatter_is_two_rows_by_three_columns_of_filled_markers(payload) -> None:
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        payload, _settings(SCATTER_ID)
    )
    grid = _grid(chart)
    assert [len(row) for row in grid] == [3, 3]
    for row in grid:
        for panel in row:
            mark = panel["mark"]
            assert mark["filled"] is True
            assert mark["type"] == "point"
            assert "fill" not in panel["encoding"]
    text = json.dumps(chart.to_dict())
    assert "transparent" not in text


def test_scatter_panels_use_each_rows_alphabet_and_the_right_y(payload) -> None:
    pairs = payload["pairs"]
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        payload, _settings(SCATTER_ID)
    )
    spec = chart.to_dict()
    for row_index, alphabet in enumerate(ALPHABETS):
        for col_index, comparison in enumerate(COMPARISONS):
            panel = _grid(chart)[row_index][col_index]
            data = spec["datasets"][panel["data"]["name"]]
            assert [r["hamming_exact"] for r in data] == _hamming_columns(
                pairs, comparison, alphabet
            )
            assert [r["fitness"] for r in data] == pytest.approx(
                _fitness_column(pairs, comparison)
            )
            assert NOUNS[alphabet] in panel["encoding"]["x"]["title"]
            ticks = panel["encoding"]["x"]["axis"]["values"]
            assert ticks == list(range(min(ticks), max(ticks) + 1))
            assert panel["encoding"]["x"]["axis"]["grid"] is False
            assert panel["encoding"]["y"]["axis"]["grid"] is False
    # The toy's two alphabets differ, or the check proves nothing.
    assert _hamming_columns(pairs, "direct", "nucleotide") != _hamming_columns(
        pairs, "direct", "amino_acid"
    )


def test_scatter_columns_share_their_y_range(payload) -> None:
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        payload, _settings(SCATTER_ID)
    )
    grid = _grid(chart)
    for col in range(3):
        top, bottom = (grid[r][col]["encoding"]["y"]["scale"]["domain"] for r in (0, 1))
        assert top == bottom
        fitness = _fitness_column(payload["pairs"], COMPARISONS[col])
        assert top[0] <= min(fitness) and top[1] >= max(fitness)
        if COMPARISONS[col] != "via_minus_direct":
            # Direct and via columns are anchored at 0 with 5% padding.
            high = max(fitness)
            assert top == pytest.approx([-0.05 * high, 1.05 * high])
    assert grid[0][0]["encoding"]["y"]["title"] == "Direct fitness difference"
    assert grid[0][1]["encoding"]["y"]["title"] == "Via-saddle fitness distance"
    assert grid[0][2]["encoding"]["y"]["title"] == "Via saddle minus direct fitness"
    assert (
        grid[1][0]["encoding"]["x"]["title"] == "Direct Hamming distance (amino acids)"
    )
    assert (
        grid[0][0]["encoding"]["x"]["title"] == "Direct Hamming distance (nucleotides)"
    )


def test_scatter_statistics_are_the_formatted_mantel_values_per_panel(payload) -> None:
    mantel = _finite_mantel(payload)
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        {"pairs": payload["pairs"], "mantel": mantel}, _settings(SCATTER_ID)
    )
    seen = set()
    for row_index, alphabet in enumerate(ALPHABETS):
        for col_index, comparison in enumerate(COMPARISONS):
            row = mantel.filter(
                (pl.col("comparison") == comparison) & (pl.col("alphabet") == alphabet)
            ).row(0, named=True)
            expected = (
                f"Spearman \u03c1 = {row['spearman_rho']:.3f} "
                f"(Mantel p = {row['mantel_p']:.3f})"
            )
            subtitle = _grid(chart)[row_index][col_index]["title"]["subtitle"]
            assert subtitle == expected
            seen.add(subtitle)
    assert len(seen) == 6
    assert (
        _grid(chart)[0][0]["title"]["subtitle"]
        == "Spearman \u03c1 = 0.050 (Mantel p = 0.013)"
    )
    text = json.dumps(chart.to_dict()).lower()
    assert "significan" not in text and "cause" not in text


def test_scatter_small_mantel_p_prints_less_than_0_001(payload) -> None:
    mantel = _finite_mantel(payload).with_columns(
        pl.when(
            (pl.col("comparison") == "direct") & (pl.col("alphabet") == "nucleotide")
        )
        .then(0.0004)
        .otherwise(pl.col("mantel_p"))
        .alias("mantel_p")
    )
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        {"pairs": payload["pairs"], "mantel": mantel}, _settings(SCATTER_ID)
    )
    assert _grid(chart)[0][0]["title"]["subtitle"] == (
        "Spearman \u03c1 = 0.050 (Mantel p < 0.001)"
    )
    assert "p = 0.001" not in json.dumps(chart.to_dict())


def test_scatter_x_domain_clears_the_farthest_jittered_point(payload) -> None:
    pairs = payload["pairs"]
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        payload, _settings(SCATTER_ID)
    )
    amount = FIGURES["figures"][SCATTER_ID].get("jitter", 0.15)
    for row_index, alphabet in enumerate(ALPHABETS):
        for col_index, comparison in enumerate(COMPARISONS):
            values = _hamming_columns(pairs, comparison, alphabet)
            low, high = _grid(chart)[row_index][col_index]["encoding"]["x"]["scale"][
                "domain"
            ]
            assert low < min(values) - amount
            assert high > max(values) + amount


def test_scatter_toy_hamming_literals(payload) -> None:
    pairs = payload["pairs"]
    assert _hamming_columns(pairs, "direct", "amino_acid") == [0, 1, 2, 1, 2, 2]
    assert _hamming_columns(pairs, "via_saddle", "amino_acid") == [0, 3, 4, 3, 4, 4]
    assert _hamming_columns(pairs, "via_minus_direct", "amino_acid") == [
        0,
        2,
        2,
        2,
        2,
        2,
    ]


def test_scatter_statistic_undefined_case(payload) -> None:
    mantel = _finite_mantel(payload).with_columns(
        pl.when(
            (pl.col("comparison") == "direct") & (pl.col("alphabet") == "amino_acid")
        )
        .then(float("nan"))
        .otherwise(pl.col("spearman_rho"))
        .alias("spearman_rho")
    )
    chart = build_peak_pair_hamming_fitness_scatter_figure(
        {"pairs": payload["pairs"], "mantel": mantel}, _settings(SCATTER_ID)
    )
    grid = _grid(chart)
    assert grid[1][0]["title"]["subtitle"] == "Spearman \u03c1 and Mantel p undefined"
    for row_index, col_index in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]:
        assert "undefined" not in grid[row_index][col_index]["title"]["subtitle"]


def test_legend_ticks_are_whole_units_only() -> None:
    assert legend_ticks(3.6) == [0, 1, 2, 3]
    assert legend_ticks(3.0) == [0, 1, 2, 3]
    assert legend_ticks(2.99) == [0, 1, 2]
    assert legend_ticks(0.5) == [0]


def _colour_legends(chart) -> list[dict]:
    found: list[dict] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            color = node.get("encoding", {}).get("color")
            if color and color.get("type") == "quantitative":
                found.append(color)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(chart.to_dict())
    return found


def test_continuous_colour_bars_span_zero_to_the_data_maximum(payload) -> None:
    chart = build_peak_pair_matrices_figure(payload, _settings(MATRICES_ID))
    legends = _colour_legends(chart)
    assert len(legends) == 2
    pairs = payload["pairs"]
    maxima = [
        float(pairs["via_saddle_fitness_distance"].max()),
        float(
            (
                pairs["via_saddle_fitness_distance"]
                - pairs["direct_fitness_difference"]
            ).max()
        ),
    ]
    fitness_max = float(
        max(
            pairs["direct_fitness_difference"].max(),
            pairs["via_saddle_fitness_distance"].max(),
        )
    )
    for color, high in zip(legends, (fitness_max, maxima[1]), strict=True):
        assert color["scale"]["domain"] == [0.0, high]
        assert color["scale"]["nice"] is False
        values = color["legend"]["values"]
        assert values == list(range(int(high // 1) + 1))
        assert color["legend"]["format"] == ".0f"


def test_matrices_legend_symbol_is_a_square(payload) -> None:
    matrices = build_peak_pair_matrices_figure(payload, _settings(MATRICES_ID))
    assert matrices.to_dict()["config"]["legend"]["symbolType"] == "square"


def test_load_inputs_reads_the_stage_variant(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from dubanevics2026topological.analysis import peak_pair_distances as stage
    from dubanevics2026topological.results import RunContext

    seen: list[object] = []
    monkeypatch.setattr(
        stage,
        "load_cached_peak_pair_distances",
        lambda ctx: seen.append(ctx) or "cached",
    )
    context = RunContext(
        output_root=tmp_path / "out", root=tmp_path, variant_name="vanilla"
    )
    inputs = build.load_inputs(["peak_pair_distances"], context=context)
    assert inputs == {"peak_pair_distances": "cached"}
    (ctx,) = seen
    assert ctx.variant_name == stage.VARIANT
    assert (
        ctx.output_root == (tmp_path / "output" / "variants" / stage.VARIANT).resolve()
    )
    # A context already on the stage variant is passed through unchanged.
    seen.clear()
    own = RunContext(
        output_root=tmp_path / "own", root=tmp_path, variant_name=stage.VARIANT
    )
    build.load_inputs(["peak_pair_distances"], context=own)
    assert seen == [own]
    assert isinstance(own, RunContext) and not isinstance(own, SimpleNamespace)


@pytest.mark.parametrize("figure_id", IDS)
def test_render_record_depends_on_the_stage_record(
    figure_id: str, payload, monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace

    provenance = {"stage": "peak-pair-distances", "artifacts": {"pairs": "digest-1"}}
    result = SimpleNamespace(provenance=provenance, **payload)
    output = tmp_path / "output"
    monkeypatch.setattr(build, "OUTPUT", output)
    monkeypatch.setattr(build, "FIGURE_DIR", output / "figures")
    monkeypatch.setattr(build, "RECORD_DIR", output / "figures/.records")
    build.build_figures(
        (figure_id,),
        _inputs_override={"peak_pair_distances": result},
        formats=["svg"],
        titled_twins=False,
    )
    records = list((output / "figures/.records").rglob(f"{figure_id}.svg.json"))
    assert len(records) == 1
    text = records[0].read_text("utf-8")
    assert "peak_pair_distances" in text and "digest-1" in text


def test_missing_column_is_an_error(payload) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        build_peak_pair_matrices_figure(
            {"pairs": payload["pairs"].drop("peak_1_dna"), "mantel": payload["mantel"]},
            _settings(MATRICES_ID),
        )


# -- direct against via-saddle scatter ----------------------------------------
# Hand-computed from tests/peak_pair_toy.py. Pairs (direct, via):
#   nucleotide  (1,2) (1,3) (3,5) (2,4) (4,6) (2,6)   excess 1 2 2 2 2 4
#   amino acid  (0,0) (1,3) (2,4) (1,3) (2,4) (2,4)   excess 0 2 2 2 2 2
#   fitness     (1,2) (2,4) (2.5,5.5) (1,3) (1.5,4.5) (0.5,3.5)   excess 1 2 3 2 3 3
# Median of six values is the mean of the third and fourth sorted values.


def _direct_via_panels(chart) -> list[dict]:
    return chart.to_dict()["hconcat"]


def test_direct_via_toy_cells_are_the_hand_computed_pairs(payload) -> None:
    pairs = payload["pairs"]
    nucleotide = direct_via_cells(pairs, "nucleotide")
    assert sorted(
        zip(
            nucleotide["direct"].to_list(),
            nucleotide["via_saddle"].to_list(),
            strict=True,
        )
    ) == sorted([(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (2, 6)])
    assert nucleotide["pairs"].sum() == PAIR_ROWS
    assert nucleotide["pairs"].to_list() == [1] * PAIR_ROWS
    amino = direct_via_cells(pairs, "amino_acid")
    counts = {
        (r["direct"], r["via_saddle"]): r["pairs"] for r in amino.iter_rows(named=True)
    }
    # One row per occupied cell; (1,3) holds two pairs and (2,4) three.
    assert counts == {(0, 0): 1, (1, 3): 2, (2, 4): 3}
    assert amino.height == 3 and amino["pairs"].sum() == PAIR_ROWS


def test_direct_via_diagonal_fraction_mean_and_median_excess_on_the_toy(
    payload,
) -> None:
    pairs = payload["pairs"]
    nt = diagonal_summary(
        pairs["nucleotide_direct_hamming"].to_list(),
        pairs["nucleotide_via_saddle_hamming"].to_list(),
    )
    aa = diagonal_summary(
        pairs["amino_acid_direct_hamming"].to_list(),
        pairs["amino_acid_via_saddle_hamming"].to_list(),
    )
    fit = diagonal_summary(
        pairs["direct_fitness_difference"].to_list(),
        pairs["via_saddle_fitness_distance"].to_list(),
    )
    # Excess sums 13, 10, 14 over six pairs (hand-computed above the helpers).
    assert nt == (0.0, pytest.approx(13 / 6), 2.0)
    assert aa == (1 / 6, pytest.approx(10 / 6), 2.0)
    assert fit == (0.0, pytest.approx(14 / 6), 2.5)


def test_median_excess_of_an_even_count_is_the_mean_of_the_two_middle_values() -> None:
    assert diagonal_summary([0, 0, 0, 0], [1, 2, 5, 9]) == (0.0, 4.25, 3.5)
    assert diagonal_summary([0, 0, 0], [1, 2, 9]) == (0.0, 4.0, 2.0)
    assert diagonal_summary([1, 1], [1, 4]) == (0.5, 1.5, 1.5)


def test_fitness_diagonal_is_exact_equality() -> None:
    assert diagonal_summary([1.0], [1.0])[0] == 1.0
    assert diagonal_summary([1.0], [1.0 + 1e-12])[0] == 0.0


def test_direct_via_figure_layout_and_text(payload) -> None:
    chart = build_peak_pair_direct_via_saddle_figure(payload, _settings(DIRECT_VIA_ID))
    panels = _direct_via_panels(chart)
    assert len(panels) == 3
    subtitles = [panel["title"]["subtitle"] for panel in panels]
    assert subtitles == [
        ["Pairs on the diagonal: 0 of 6 (0%)", "Mean / median excess: 2.2 / 2"],
        ["Pairs on the diagonal: 1 of 6 (17%)", "Mean / median excess: 1.7 / 2"],
        ["Pairs on the diagonal: 0 of 6 (0%)", "Mean / median excess: 2.333 / 2.5"],
    ]
    text = json.dumps(chart.to_dict())
    for forbidden in (
        "\u03c1",
        "Spearman",
        "Mantel",
        "p-value",
        "p =",
        "jitter",
        "tolerance",
        "raw fitness units",
        "via saddle minus direct)",
    ):
        assert forbidden not in text
    for title in (
        "Direct Hamming distance (nucleotides)",
        "Via-saddle Hamming distance (nucleotides)",
        "Direct Hamming distance (amino acids)",
        "Via-saddle Hamming distance (amino acids)",
        "Direct fitness difference",
        "Via-saddle fitness distance",
    ):
        assert title in text


def test_direct_via_panels_are_square_dashed_padded_gridless_with_identical_ticks(
    payload,
) -> None:
    chart = build_peak_pair_direct_via_saddle_figure(payload, _settings(DIRECT_VIA_ID))
    expected_max = [6, 4, 5.5]
    for index, (panel, high) in enumerate(
        zip(_direct_via_panels(chart), expected_max, strict=True)
    ):
        assert panel["width"] == panel["height"]
        layers = panel["layer"]
        rules = [layer for layer in layers if layer["mark"]["type"] == "line"]
        assert len(rules) == 1 and rules[0]["mark"]["strokeDash"]
        pad = 0.05 * high
        expected = [pytest.approx(-pad), pytest.approx(high + pad)]
        for layer in layers:
            x, y = layer["encoding"]["x"], layer["encoding"]["y"]
            assert x["scale"]["domain"] == expected
            assert y["scale"]["domain"] == expected
            assert x["axis"]["grid"] is False and y["axis"]["grid"] is False
            assert x["axis"]["values"] == y["axis"]["values"]
        ticks = layers[0]["encoding"]["x"]["axis"]["values"]
        if index < 2:
            assert ticks == list(range(high + 1))
        else:
            assert ticks == [0, 2, 4]
        # The dashed y = x line spans the padded domain.
        data = chart.to_dict()["datasets"][rules[0]["data"]["name"]]
        assert [row["direct"] for row in data] == pytest.approx(
            [-0.05 * high, 1.05 * high]
        )
    config = chart.to_dict()["config"]
    assert config["axis"]["grid"] is False


@pytest.mark.parametrize(
    ("high", "expected"),
    [
        (3.6, [0, 1, 2, 3]),
        (0.37, [0, 0.1, 0.2, 0.3]),
        (10, [0, 2, 4, 6, 8, 10]),
        (0, [0.0]),
    ],
)
def test_fitness_ticks_rule(high: float, expected: list[float]) -> None:
    assert fitness_ticks(high) == pytest.approx(expected)


def test_padded_range_survives_zero_range() -> None:
    low, top = padded_range(0, 0)
    assert low < 0 < top
    low, top = padded_range(0, -1)
    assert low < 0 < top
    assert padded_range(0, 10) == pytest.approx([-0.5, 10.5])


def test_fitness_markers_are_filled_mid_grey_circles_without_outline(payload) -> None:
    chart = build_peak_pair_direct_via_saddle_figure(payload, _settings(DIRECT_VIA_ID))
    layers = _direct_via_panels(chart)[2]["layer"]
    marks = [layer["mark"] for layer in layers if layer["mark"]["type"] == "point"]
    assert len(marks) == 1
    table = FIGURES["figures"][DIRECT_VIA_ID]
    assert marks[0]["filled"] is True and marks[0]["shape"] == "circle"
    assert marks[0]["color"] == table["fitness_color"] == "#777777"
    assert marks[0]["strokeWidth"] == 0
    assert marks[0]["opacity"] == table["fitness_opacity"] == 0.4
    for panel in _direct_via_panels(chart)[:2]:
        assert any(layer["mark"]["type"] == "square" for layer in panel["layer"])


def test_no_peak_pair_axis_or_colour_bar_title_says_raw_fitness_units(payload) -> None:
    for figure_id, builder in (
        (SCATTER_ID, build_peak_pair_hamming_fitness_scatter_figure),
        (MATRICES_ID, build_peak_pair_matrices_figure),
        (DIRECT_VIA_ID, build_peak_pair_direct_via_saddle_figure),
    ):
        text = json.dumps(builder(payload, _settings(figure_id)).to_dict())
        assert "raw fitness units" not in text


def test_direct_via_hamming_cells_are_grey_squares_sized_by_count(payload) -> None:
    chart = build_peak_pair_direct_via_saddle_figure(payload, _settings(DIRECT_VIA_ID))
    table = FIGURES["figures"][DIRECT_VIA_ID]
    scales = []
    for panel in _direct_via_panels(chart)[:2]:
        squares = [
            layer for layer in panel["layer"] if layer["mark"]["type"] == "square"
        ]
        assert len(squares) == 1
        mark = squares[0]["mark"]
        assert mark["color"] == table["square_color"]
        assert mark["opacity"] == table["square_opacity"]
        encoding = squares[0]["encoding"]
        # One grey colour, no colour channel (so no colour bar); area carries the count.
        assert "color" not in encoding and "fill" not in encoding
        size = encoding["size"]
        assert size["field"] == "pairs" and size["type"] == "quantitative"
        assert size["scale"]["type"] == "linear" and size["scale"]["zero"] is True
        # Toy maximum cell count is 3: area runs linearly from 0 pairs to 3 pairs.
        assert size["scale"]["domain"] == [0, 3]
        assert size["scale"]["range"] == table["square_size_range"]
        assert size["scale"]["range"][0] == 0  # so area is proportional to the count
        scales.append(size["scale"])
    assert scales[0] == scales[1]  # one scale shared by the two Hamming panels
    # The size legend stands in the first panel only; it names 1, 10 and 100, none above the maximum.
    first, second = (
        next(l for l in p["layer"] if l["mark"]["type"] == "square")["encoding"]["size"]
        for p in _direct_via_panels(chart)[:2]
    )
    assert first["legend"]["values"] == [1] and first["legend"]["symbolType"] == "square"
    assert second["legend"] is None
    # Fitness points are not squares and nothing is coloured by count.
    assert "pairs" not in json.dumps(_direct_via_panels(chart)[2])
    text = json.dumps(chart.to_dict())
    assert "Pairs in the cell" in text and "log" not in json.dumps(scales)
    datasets = list(chart.to_dict()["datasets"].values())
    xs = sorted({row["direct"] for data in datasets for row in data if "pairs" in row})
    assert all(float(x).is_integer() for x in xs)


def test_size_legend_counts_are_one_ten_and_a_hundred_up_to_the_maximum() -> None:
    assert legend_counts(1) == [1]
    assert legend_counts(3) == [1]
    assert legend_counts(10) == [1, 10]
    assert legend_counts(30) == [1, 10]
    assert legend_counts(450) == [1, 10, 100]


def test_direct_via_legend_counts_on_real_like_counts(payload) -> None:
    pairs = pl.concat([payload["pairs"]] * 150)  # largest cell count becomes 450
    chart = build_peak_pair_direct_via_saddle_figure(
        {**payload, "pairs": pairs}, _settings(DIRECT_VIA_ID)
    )
    panel = _direct_via_panels(chart)[0]
    size = next(l for l in panel["layer"] if l["mark"]["type"] == "square")["encoding"]["size"]
    assert size["scale"]["domain"] == [0, 450]
    assert size["legend"]["values"] == [1, 10, 100]


def test_direct_via_config_values() -> None:
    table = FIGURES["figures"][DIRECT_VIA_ID]
    for key in (
        "panel_size",
        "square_size_range",
        "square_color",
        "square_opacity",
        "fitness_color",
        "fitness_opacity",
        "dash",
        "diagonal_color",
    ):
        assert key in table
    for obsolete in ("jitter", "marker_size", "count_grey_low", "circle_stroke"):
        assert obsolete not in table


# -- the combined figure (Supplementary S15) -----------------------------------


def _combined_settings(**overrides) -> dict:
    return _settings(COMBINED_ID, **overrides)


def test_combined_is_a_default_vanilla_figure_with_its_own_table() -> None:
    spec = registry.get_spec(COMBINED_ID)
    assert COMBINED_ID == "peak_pair_distances_combined"
    assert spec.default is True
    assert spec.inputs == frozenset({"peak_pair_distances"})
    assert spec.variants == frozenset({"vanilla"})
    assert spec.config_table == COMBINED_ID
    assert not spec.multi
    assert registry.renderer_file(spec) == "peak_pair_figures.py"
    assert COMBINED_ID in FIGURES["figures"]
    # the three figures it is built from stay opt-in
    for figure_id in IDS:
        assert registry.get_spec(figure_id).default is False


def test_combined_is_supplementary_s15_in_the_manuscript_map() -> None:
    entries = tomllib.loads(
        (Path(build.ROOT) / "config/manuscript.toml").read_text("utf-8")
    )["figure"]
    (entry,) = [e for e in entries if e.get("number") == "S15"]
    assert entry["section"] == "supplementary"
    assert entry["desc"] == "peak_pair_distances"
    assert entry["source"] == COMBINED_ID
    assert registry.get_spec(entry["source"]).default


def _rows(chart) -> list[list[dict]]:
    return [row["hconcat"] for row in chart.to_dict()["vconcat"]]


def test_combined_has_three_rows_of_three_panels(payload) -> None:
    chart = build_peak_pair_distances_combined_figure(payload, _combined_settings())
    assert [len(row) for row in _rows(chart)] == [3, 3, 3]


def test_combined_rows_are_heat_maps_direct_via_and_histograms(payload) -> None:
    chart = build_peak_pair_distances_combined_figure(payload, _combined_settings())
    heat, direct_via, histograms = _rows(chart)
    # Row 1: the three heat maps (Hamming, fitness, difference), titles as the matrices figure.
    assert [panel["title"]["text"] for panel in heat] == [
        "Hamming distance",
        "Fitness distance",
        "Difference",
    ]
    assert all(
        panel.get("mark", {}).get("type") == "rect"
        or any(layer["mark"]["type"] == "rect" for layer in panel.get("layer", []))
        for panel in heat
    )
    # Row 2: nucleotide and amino-acid squares, then filled fitness circles.
    assert [panel["title"]["text"] for panel in direct_via] == [
        "Nucleotide Hamming distance",
        "Amino-acid Hamming distance",
        "Fitness",
    ]
    types = [{layer["mark"]["type"] for layer in panel["layer"]} for panel in direct_via]
    assert types == [{"line", "square"}, {"line", "square"}, {"line", "point"}]
    # Row 3: one bar histogram under each, no title.
    assert all(panel["mark"]["type"] == "bar" for panel in histograms)
    assert all("title" not in panel for panel in histograms)
    # No Hamming-against-fitness rows any more.
    assert "Spearman" not in json.dumps(chart.to_dict())


def test_combined_row_one_is_the_matrices_figure_unchanged(payload) -> None:
    combined = build_peak_pair_distances_combined_figure(payload, _combined_settings())
    matrices = build_peak_pair_matrices_figure(payload, _settings(MATRICES_ID)).to_dict()
    heat = _rows(combined)[0]
    # Same layers and scales; only the left axis gets the combined figure's alignment extent.
    for panel, original in zip(heat, matrices["hconcat"], strict=True):
        assert _strip_axis_alignment(panel) == _strip_axis_alignment(original)
    assert heat[0]["width"] == heat[0]["height"] == len(peak_order(payload["pairs"])) * 14


def _strip_axis_alignment(node):
    """``node`` with the alignment-only axis keys removed (``minExtent``, the blank title)."""
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key == "minExtent":
                continue
            if key == "title" and value == "\u00a0":
                continue
            out[key] = _strip_axis_alignment(value)
        # A y channel whose title was the blank one has none in the original (title=None).
        return {k: v for k, v in out.items() if not (k == "title" and v is None)}
    if isinstance(node, list):
        return [_strip_axis_alignment(v) for v in node]
    return node


def test_combined_columns_line_up_with_the_heat_map_width(payload) -> None:
    chart = build_peak_pair_distances_combined_figure(payload, _combined_settings())
    heat, direct_via, histograms = _rows(chart)
    cell = FIGURES["figures"][COMBINED_ID]["matrices"]["cell_size"]
    width = len(peak_order(payload["pairs"])) * cell
    assert [panel["width"] for panel in heat] == [width] * 3
    assert [panel["width"] for panel in direct_via] == [width] * 3
    assert [panel["width"] for panel in histograms] == [width] * 3
    spec = chart.to_dict()
    gaps = {row["spacing"] for row in _rows_specs(spec)}
    assert gaps == {FIGURES["figures"][COMBINED_ID]["panel_gap"]}
    # Every row's left axis has the same minimum extent, so plot areas start at one x.
    extent = FIGURES["figures"][COMBINED_ID]["axis_min_extent"]
    for row in (heat, direct_via, histograms):
        for panel in row:
            assert _left_axis_extents(panel) == {extent}, panel.get("title")


def _rows_specs(spec) -> list[dict]:
    return spec["vconcat"]


def _left_axis_extents(panel: dict) -> set[int]:
    found = set()
    layers = panel.get("layer", [panel])
    for layer in layers:
        axis = layer.get("encoding", {}).get("y", {}).get("axis")
        if isinstance(axis, dict) and "minExtent" in axis:
            found.add(axis["minExtent"])
    return found


def test_combined_histograms_are_via_minus_direct_over_all_pairs(payload) -> None:
    pairs = payload["pairs"]
    chart = build_peak_pair_distances_combined_figure(payload, _combined_settings())
    spec = chart.to_dict()
    row = spec["vconcat"][2]["hconcat"]
    data = [spec["datasets"][panel["data"]["name"]] for panel in row]
    for rows, alphabet in zip(data[:2], ALPHABETS, strict=True):
        excess = _hamming_columns(pairs, "via_minus_direct", alphabet)
        expected = {v: excess.count(v) for v in set(excess)}
        assert {r["difference"]: r["pairs"] for r in rows} == expected
        assert sum(r["pairs"] for r in rows) == pairs.height
        # Integer bars centred on their value, x starting at 0.
        assert all(r["right"] > r["left"] for r in rows)
    fitness = np.asarray(_fitness_column(pairs, "via_minus_direct"))
    bins = FIGURES["figures"][COMBINED_ID]["direct_via_saddle"]["histogram_bins"]
    counts, edges = np.histogram(fitness, bins=bins, range=(0.0, fitness.max()))
    assert [r["pairs"] for r in data[2]] == counts.tolist()
    assert [r["left"] for r in data[2]] == pytest.approx(edges[:-1].tolist())
    assert sum(r["pairs"] for r in data[2]) == pairs.height
    assert min(fitness) >= 0
    # Titles, y = pairs, neutral grey, x from 0.
    titles = [panel["encoding"]["x"]["title"] for panel in row]
    assert titles == [
        "Via saddle minus direct Hamming distance (nucleotides)",
        "Via saddle minus direct Hamming distance (amino acids)",
        "Via-saddle minus direct fitness distance",
    ]
    for panel in row:
        assert panel["encoding"]["y"]["title"] == "Pairs"
        assert panel["mark"]["color"] == "#9e9e9e"
        assert panel["encoding"]["x"]["axis"]["values"][0] == 0
    assert row[2]["encoding"]["x"]["scale"]["domain"][0] == 0


def test_difference_histograms_bin_from_zero_and_keep_every_pair(payload) -> None:
    frames = difference_histograms(payload["pairs"], 4)
    assert frames["fitness"].height == 4
    assert frames["fitness"]["left"][0] == 0.0
    for frame in frames.values():
        assert frame["pairs"].sum() == payload["pairs"].height


def test_combined_opt_in_rows_two_matches_the_opt_in_direct_via_marks(payload) -> None:
    combined = build_peak_pair_distances_combined_figure(
        payload, _combined_settings()
    ).to_dict()
    direct_via = build_peak_pair_direct_via_saddle_figure(
        payload, _settings(DIRECT_VIA_ID)
    ).to_dict()
    for panel, original in zip(
        combined["vconcat"][1]["hconcat"], direct_via["hconcat"], strict=True
    ):
        # The same marks and encodings; the combined panels only differ in plot size
        # and the left axis alignment extent.
        for layer, other in zip(panel["layer"], original["layer"], strict=True):
            assert layer["mark"] == other["mark"]
            assert layer["encoding"]["x"] == other["encoding"]["x"]
            assert layer["encoding"]["y"]["scale"] == other["encoding"]["y"]["scale"]
            assert layer["encoding"].get("size") == other["encoding"].get("size")


def test_the_two_untouched_opt_ins_render_as_before(payload) -> None:
    # No alignment key is configured for them, so their axes carry no minExtent/blank title.
    for figure_id, builder in (
        (MATRICES_ID, build_peak_pair_matrices_figure),
        (SCATTER_ID, build_peak_pair_hamming_fitness_scatter_figure),
    ):
        text = json.dumps(builder(payload, _settings(figure_id)).to_dict())
        assert "minExtent" not in text and "\\u00a0" not in text
        assert "axis_min_extent" not in FIGURES["figures"][figure_id]


def test_combined_appearance_matches_the_opt_in_tables() -> None:
    table = FIGURES["figures"][COMBINED_ID]
    matrices = FIGURES["figures"][MATRICES_ID]
    direct_via = FIGURES["figures"][DIRECT_VIA_ID]
    for key, value in table["matrices"].items():
        assert matrices[key] == value, key
    for key, value in table["direct_via_saddle"].items():
        if key.startswith("histogram_"):
            continue
        assert direct_via[key] == value, key
    assert table["panel_gap"] == matrices["panel_gap"] == direct_via["panel_gap"]
    assert "hamming_fitness" not in table


def test_combined_heading_is_the_titled_twins_only(payload) -> None:
    from dubanevics2026topological.figures._title_flag import without_headings

    titled = build_peak_pair_distances_combined_figure(payload, _combined_settings())
    assert titled.to_dict()["title"]["text"] == "Peak-pair distances"
    plain, dropped = without_headings(titled)
    assert dropped == 1
    assert "title" not in plain.to_dict()
    # panel titles (the diagonal statistics) are content and stay
    assert "Pairs on the diagonal" in json.dumps(plain.to_dict())
    # no panel letters on a supplementary figure
    assert "panel_letter" not in json.dumps(titled.to_dict())
