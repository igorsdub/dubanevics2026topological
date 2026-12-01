"""Supplementary S16, the single-stop-codon figure by codon position: helpers, spec structure, registry and config."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import vl_convert as vlc

from dubanevics2026topological.figures import registry
from dubanevics2026topological.figures import stop_codon_fitness as scf

ROOT = Path(__file__).parents[1]
THRESHOLD = -0.5


# -- classification ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("TAAGCCGAT", ("TAA", 1)),
        ("GCCTAGGAT", ("TAG", 2)),
        ("GCCGATTGA", ("TGA", 3)),
        ("TAATAAGCC", None),  # two stops
        ("TAGGCCTGA", None),  # two different stops
        ("GCCGATCTC", None),  # none (the wild type)
        ("ATAAGCCGA", None),  # TAA out of frame is not a codon
    ],
)
def test_single_stop_reads_the_codon_and_its_position(sequence, expected) -> None:
    assert scf.single_stop(sequence) == expected


def _growth() -> pl.DataFrame:
    rows = [
        # sequence, s, se, stop_codon_count
        ("GCCGATCTC", 0.0, 0.03, 0),
        ("TAAGCCGAT", -0.9, 0.04, 1),
        ("TAACTCGAT", -0.8, 0.05, 1),
        ("GCCTAGGAT", -0.4, 0.04, 1),
        ("GCCGATTGA", -0.7, 0.06, 1),
        ("TAATAAGCC", -1.0, 0.05, 2),
        ("TAGTGAGCC", -1.1, 0.05, 2),
        ("GATGCCTAG", float("nan"), 0.05, 1),  # not finite: dropped
    ]
    return pl.DataFrame(rows, schema=["dna_sequence", "s", "se_pooled", "stop_codon_count"], orient="row")


def test_only_sequences_with_one_stop_are_kept_with_codon_and_position() -> None:
    single = scf.single_stop_sequences(_growth())
    assert single["dna_sequence"].to_list() == ["TAAGCCGAT", "TAACTCGAT", "GCCTAGGAT", "GCCGATTGA"]
    assert single["stop_codon"].to_list() == ["TAA", "TAA", "TAG", "TGA"]
    assert single["position"].to_list() == [1, 1, 2, 3]


def test_a_count_that_disagrees_with_the_sequence_or_a_missing_column_stops_the_figure() -> None:
    bad = _growth().with_columns(pl.when(pl.col("dna_sequence") == "GCCGATCTC").then(1).otherwise(pl.col("stop_codon_count")).alias("stop_codon_count"))
    with pytest.raises(ValueError, match="exactly one stop codon"):
        scf.single_stop_sequences(bad)
    with pytest.raises(ValueError, match="missing columns"):
        scf.single_stop_sequences(_growth().drop("stop_codon_count"))


# -- statistics --------------------------------------------------------------------------


def test_mann_whitney_known_values() -> None:
    u, p = scf.mann_whitney([1, 2, 3], [4, 5, 6])
    assert u == 0.0 and p == pytest.approx(0.1)  # exact: 2 / C(6, 3)
    u, p = scf.mann_whitney([1, 2, 3, 4], [5, 6, 7, 8])
    assert u == 0.0 and p == pytest.approx(2 / 70)
    u, p = scf.mann_whitney([4, 5, 6], [1, 2, 3])
    assert u == 9.0 and p == pytest.approx(0.1)
    assert scf.mann_whitney([1, 1], [1, 1])[1] == pytest.approx(1.0)


def test_holm_adjustment_known_values() -> None:
    assert scf.holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert scf.holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # monotone: 0.9 -> 1.0
    assert scf.holm_adjust([]) == []


def test_p_labels() -> None:
    assert scf.p_label(0.0004) == "p < 0.001"
    assert scf.p_label(0.01234) == "p = 0.012"
    assert scf.p_label(1.0) == "p = 1.000"


def _single(per_group: int, empty: tuple[str, int] | None = None) -> pl.DataFrame:
    """A single-stop table (codon, position, fitness) with TAG shifted up."""
    rng = np.random.default_rng(3)
    rows = []
    for codon in scf.STOP_CODONS:
        for position in scf.POSITIONS:
            if (codon, position) == empty:
                continue
            shift = 0.5 if codon == "TAG" else 0.0
            rows.extend((codon, position, float(v)) for v in rng.normal(-0.9 + shift, 0.2, per_group))
    return pl.DataFrame(rows, schema=["stop_codon", "position", "fitness"], orient="row")


def test_the_nine_comparisons_are_holm_adjusted_together() -> None:
    rows = scf.position_comparisons(_single(40))
    assert len(rows) == 9
    assert [(r["position"], r["a"], r["b"]) for r in rows[:3]] == [
        (1, "TAA", "TAG"),
        (1, "TAG", "TGA"),
        (1, "TAA", "TGA"),
    ]
    assert scf.holm_adjust([r["p"] for r in rows]) == pytest.approx([r["p_holm"] for r in rows])
    assert all(r["p_holm"] >= r["p"] for r in rows)
    assert all(r["n_a"] == 40 for r in rows)


def test_an_untestable_pair_leaves_the_holm_family() -> None:
    rows = scf.position_comparisons(_single(5, empty=("TGA", 3)))
    untested = {(r["position"], r["a"], r["b"]) for r in rows if r["p"] is None}
    assert untested == {(3, "TAG", "TGA"), (3, "TAA", "TGA")}
    assert all(r["p_holm"] is None for r in rows if r["p"] is None)
    assert sum(r["p_holm"] is not None for r in rows) == 7


# -- spec structure ----------------------------------------------------------------------


def _synthetic():
    """9-nt sequences; ``per_group`` per cell; peaks are two per cell."""
    rows = [("GCCGATCTC", 0.0, 0.03, 0)]
    peaks: list[str] = []
    rng = np.random.default_rng(5)
    bases = "ACG"
    for ci, codon in enumerate(scf.STOP_CODONS):
        for position in scf.POSITIONS:
            made = 0
            for a in bases:
                for b in bases:
                    filler = a + b + "C"
                    codons = {
                        1: [codon, "GAT", filler],
                        2: ["GCC", codon, filler],
                        3: [filler, "GAT", codon],
                    }[position]
                    sequence = "".join(codons)
                    if scf.single_stop(sequence) != (codon, position):
                        continue
                    rows.append((sequence, float(rng.normal(-0.9 + 0.5 * (ci == 1), 0.2)), 0.04, 1))
                    made += 1
                    if made <= 2:
                        peaks.append(sequence)
    frame = pl.DataFrame(rows, schema=["dna_sequence", "s", "se_pooled", "stop_codon_count"], orient="row")
    return {"growth_rates": frame, "peak_sequences": peaks}


def _settings() -> dict:
    figures = tomllib.loads((ROOT / "config" / "figures.toml").read_text("utf-8"))
    figures["figures"][scf.BY_POSITION_ID].update(panel_size=150)
    return {"figures": figures, "analysis": {"clamped": {"published_functional_threshold": THRESHOLD}}}


def _marks(layer: dict) -> dict:
    mark = layer["mark"]
    return mark if isinstance(mark, dict) else {"type": mark}


def _rows(spec: dict, layer: dict) -> list[dict]:
    data = layer["data"]
    return data["values"] if "values" in data else spec["datasets"][data["name"]]


def _triangles(panel: dict) -> list[dict]:
    return [l for l in panel["layer"] if _marks(l).get("shape") == "triangle-up"]


def _texts(panel: dict) -> list[str]:
    return [str(_marks(l)["text"]) for l in panel["layer"] if "text" in _marks(l)]


def _x_axis(panel: dict) -> dict:
    """The x axis of a panel: the first layer that encodes x with an axis."""
    return next(
        l["encoding"]["x"]["axis"]
        for l in panel["layer"]
        if isinstance(l["encoding"].get("x"), dict) and l["encoding"]["x"].get("axis")
    )


def test_the_by_position_figure_has_three_panels_with_every_layer_and_nine_p_values() -> None:
    payload = _synthetic()
    spec = scf.build_stop_codon_fitness_by_position_figure(payload, _settings()).to_dict()
    assert len(spec["vconcat"]) == 3  # row 1, legend, footer
    assert "title" not in spec
    panels = spec["vconcat"][0]["hconcat"]
    assert len(panels) == 3
    single = scf.with_peak_flag(scf.single_stop_sequences(payload["growth_rates"]), payload["peak_sequences"])
    comparisons = scf.position_comparisons(single)
    p_texts = 0
    for index, panel in enumerate(panels):
        position = scf.POSITIONS[index]
        assert panel["title"]["text"] == f"AA position {25 + position}"
        kinds = [_marks(l)["type"] for l in panel["layer"]]
        # No violin: neither the fill nor its outline.
        assert "area" not in kinds and "line" not in kinds
        assert "rule" in kinds and "circle" in kinds
        (triangles,) = _triangles(panel)
        group_peaks = int(single.filter(pl.col("position") == position)["is_peak"].sum())
        assert len(_rows(spec, triangles)) == group_peaks == 6
        texts = [t for t in _texts(panel) if t.startswith("p ")]
        expected = [scf.p_label(r["p_holm"]) for r in comparisons if r["position"] == position]
        assert texts == expected
        p_texts += len(texts)
        # Group counts and peak counts under each x label.
        label_expr = _x_axis(panel)["labelExpr"]
        for codon in scf.STOP_CODONS:
            n = single.filter((pl.col("position") == position) & (pl.col("stop_codon") == codon)).height
            assert f"'n = {n}'" in label_expr and "'2 peaks'" in label_expr
    assert p_texts == 9


def test_the_figure_converts_to_png() -> None:
    payload = _synthetic()
    assert vlc.vegalite_to_png(scf.build_stop_codon_fitness_by_position_figure(payload, _settings()).to_dict())[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_published_peaks_come_from_the_published_variant_leaf_table() -> None:
    from types import SimpleNamespace

    leaves = pl.DataFrame({"peak_sequence": ["TAAGCCGAT", "GCCTAGGAT"]})
    comparisons = {
        "panels": {
            scf.PUBLISHED_VARIANT: {"leaf_tables": SimpleNamespace(leaves=leaves)},
            "threshold=reflected_fdr=none": {"leaf_tables": SimpleNamespace(leaves=pl.DataFrame({"peak_sequence": ["x"]}))},
        }
    }
    assert scf.PUBLISHED_VARIANT == "threshold=published_fdr=none"
    assert scf.peak_sequences_of(comparisons) == ["TAAGCCGAT", "GCCTAGGAT"]
    with pytest.raises(ValueError, match="lacks"):
        scf.peak_sequences_of({"panels": {}})


def test_the_compose_step_hands_over_the_growth_table_and_the_peaks() -> None:
    from types import SimpleNamespace

    frame = _growth()
    comparisons = {
        "panels": {scf.PUBLISHED_VARIANT: {"leaf_tables": SimpleNamespace(leaves=pl.DataFrame({"peak_sequence": ["TAAGCCGAT"]}))}}
    }
    inputs = {"growth_rates": SimpleNamespace(growth_rates=frame), "four_graph_comparisons": comparisons}
    payload = registry._COMPOSERS[scf.BY_POSITION_ID](inputs, {})
    assert payload["growth_rates"] is frame and payload["peak_sequences"] == ["TAAGCCGAT"]


# -- registry and configuration ----------------------------------------------------------


def test_the_figure_is_a_default_figure_with_its_inputs_and_config_table() -> None:
    spec = registry.get_spec(scf.BY_POSITION_ID)
    assert spec.default is True
    assert spec.inputs == {"growth_rates", "four_graph_comparisons"}
    assert spec.config_table == scf.BY_POSITION_ID
    assert "stop_codon_fitness.py" in registry.renderer_file(spec)
    tables = tomllib.loads((ROOT / "config" / "figures.toml").read_text("utf-8"))["figures"]
    assert scf.BY_POSITION_ID in tables
    assert scf.GRID_ID == "stop_codon_fitness_grid" and scf.GRID_ID in tables


def test_the_figure_is_supplementary_s16() -> None:
    manuscript = tomllib.loads((ROOT / "config" / "manuscript.toml").read_text("utf-8"))
    (entry,) = [e for e in manuscript["figure"] if e.get("number") == "S16"]
    assert entry["section"] == "supplementary"
    assert entry["source"] == scf.BY_POSITION_ID
    assert entry["desc"] == "stop_codon_fitness"


def test_the_stop_codon_symbols_match_the_repository_alphabet() -> None:
    from dubanevics2026topological.analysis.codon_entropy_populations import _STOP_TRANSLATION
    from dubanevics2026topological.rawdata.make_raw import STOP_SYMBOLS

    assert scf.STOP_CODON_SYMBOLS == _STOP_TRANSLATION == STOP_SYMBOLS
    assert scf.STOP_CODON_SYMBOLS == {"TAA": "%", "TAG": "^", "TGA": "&"}


def _spec_dict() -> dict:
    return scf.build_stop_codon_fitness_by_position_figure(_synthetic(), _settings()).to_dict()


def test_one_shared_y_axis_on_the_left_panel_with_min_zero_max_ticks() -> None:
    payload = _synthetic()
    spec = _spec_dict()
    panels = spec["vconcat"][0]["hconcat"]
    single = scf.single_stop_sequences(payload["growth_rates"])
    from dubanevics2026topological.figures._leaf_data import fitness_axis

    domain, ticks = fitness_axis(single["fitness"].min(), single["fitness"].max(), {"fitness_padding_fraction": 0.05})
    assert len(ticks) == 3 and 0.0 in ticks
    threshold = _settings()["analysis"]["clamped"]["published_functional_threshold"]
    ticks = sorted({*ticks, threshold})
    for index, panel in enumerate(panels):
        ys = [l["encoding"]["y"] for l in panel["layer"] if "y" in l.get("encoding", {}) and isinstance(l["encoding"]["y"], dict) and "field" in l["encoding"]["y"]]
        assert ys
        for y in ys:
            assert y["scale"]["domain"] == pytest.approx(domain)
            if index == 0:
                # Data minimum, the Papkou threshold, 0 and the data maximum; the threshold in
                # three decimals as on Figure 6, the others in one.
                assert y["axis"]["values"] == pytest.approx(ticks) and len(ticks) == 4
                assert f"abs(datum.value - ({float(threshold)!r})) < 1e-9 ? '.3f' : '.1f'" in y["axis"]["labelExpr"]
                assert y["axis"]["title"] == "Fitness (WT = 0)"
            else:
                assert y["axis"] is None
    assert spec["vconcat"][0]["resolve"]["scale"]["y"] == "shared"


def test_x_labels_carry_the_codon_symbol() -> None:
    spec = _spec_dict()
    expr = _x_axis(spec["vconcat"][0]["hconcat"][0])["labelExpr"]
    for codon, symbol in scf.STOP_CODON_SYMBOLS.items():
        assert f"'{codon} ({symbol})'" in expr
    assert "'n = " in expr and "peaks'" in expr


def test_the_headers_sit_just_above_the_brackets() -> None:
    appearance = tomllib.loads((ROOT / "config" / "figures.toml").read_text("utf-8"))["figures"]["stop_codon_fitness_by_position"]
    spec = _spec_dict()
    offset = spec["vconcat"][0]["hconcat"][0]["title"]["offset"]
    # Vega measures the offset from the drawn bracket text, so it is the clearance alone.
    assert offset == appearance["bracket_title_clearance"] <= 15


def test_the_legend_row_and_the_footer_are_in_both_renders() -> None:
    from dubanevics2026topological.figures._title_flag import without_headings

    chart = scf.build_stop_codon_fitness_by_position_figure(_synthetic(), _settings())
    main, removed = without_headings(chart)
    assert removed == 0  # the figure carries no title
    for built in (chart, main):
        spec = built.to_dict()
        legend_texts = [
            _rows(spec, l)[0].get("label") or _rows(spec, l)[0].get("text")
            for l in spec["vconcat"][1]["layer"]
            if _marks(l)["type"] == "text"
        ]
        assert legend_texts == ["peak (Papkou graph)", "Papkou threshold", "Stop codon strength: TGA < TAG < TAA"]
        # The footer is the last part: the p-value line.
        footer = spec["vconcat"][-1]
        assert [r["text"] for r in _rows(spec, footer)] == list(scf.FOOTER_LINES)
    # The legend row has the dashed sample and the peak triangle only.
    legend = chart.to_dict()["vconcat"][1]["layer"]
    assert [_marks(l)["type"] for l in legend] == ["point", "text", "rule", "text", "text"]
    assert _marks(legend[0])["shape"] == "triangle-up" and _marks(legend[0])["fill"] == "#a50f15" and _marks(legend[2])["strokeDash"]


def test_the_legend_row_uses_the_tick_label_font_size() -> None:
    chart = scf.build_stop_codon_fitness_by_position_figure(_synthetic(), _settings())
    size = _settings()["figures"]["rendering"].get("font_size", 15)
    legend = chart.to_dict()["vconcat"][1]["layer"]
    assert {_marks(l)["fontSize"] for l in legend if _marks(l)["type"] == "text"} == {size}


def test_the_config_has_no_violin_keys_and_numbers_the_amino_acid_positions() -> None:
    appearance = tomllib.loads((ROOT / "config" / "figures.toml").read_text("utf-8"))["figures"]["stop_codon_fitness_by_position"]
    assert not [key for key in appearance if key.startswith("violin")]
    assert appearance["first_amino_acid_position"] == scf.FIRST_AMINO_ACID_POSITION == 26


# -- footer and configuration -------------------------------------------------------------


def test_the_footer_is_the_p_value_line_only() -> None:
    assert len(scf.FOOTER_LINES) == 1
    text = " ".join(scf.FOOTER_LINES)
    for phrase in ("Mann\u2013Whitney", "Holm-adjusted across the nine comparisons"):
        assert phrase in text, phrase
    assert "heat map" not in text.lower() and "functional" not in text.lower()


def test_the_heat_map_row_and_its_helpers_are_gone() -> None:
    for name in ("heat_map_row", "colour_bar", "heat_bound", "summarise_differences", "stop_amino_acid_differences", "residue_background_sets", "functional_stop_counts", "GENETIC_CODE", "AMINO_ACID_ORDER"):
        assert not hasattr(scf, name), name
    appearance = tomllib.loads((ROOT / "config" / "figures.toml").read_text("utf-8"))["figures"][scf.BY_POSITION_ID]
    assert not [key for key in appearance if key.startswith("heat_")]
    assert "median_width" not in appearance and "median_half_width" not in appearance


def test_the_swarm_is_crimson_at_low_opacity_and_peaks_are_unoutlined_crimson_triangles_on_top() -> None:
    spec = _spec_dict()
    figures = _settings()["figures"]
    crimson = figures["rendering"]["stop_codon_color"]
    tree_opacity = figures["rendering"]["stop_codon_tree_opacity"]
    for panel in spec["vconcat"][0]["hconcat"]:
        kinds = [_marks(l)["type"] for l in panel["layer"]]
        dots = next(l for l in panel["layer"] if _marks(l)["type"] == "circle")
        assert _marks(dots)["color"] == crimson and _marks(dots)["opacity"] == 0.3
        # No median rule: only the threshold rule and the bracket rules remain.
        assert not [l for l in panel["layer"] if _marks(l)["type"] == "rule" and "x2" in l["encoding"] and len(_rows(spec, l)) == 3]
        (triangles,) = _triangles(panel)
        mark = _marks(triangles)
        assert mark["fill"] == crimson and mark["fillOpacity"] == tree_opacity == 0.7
        assert "stroke" not in mark and mark["strokeWidth"] == 0
        assert "peak_stroke_width" not in figures["figures"][scf.BY_POSITION_ID]
        assert panel["layer"].index(triangles) > panel["layer"].index(dots)
        assert kinds.count("circle") == 1


def test_the_config_has_no_box_or_near_cognate_keys() -> None:
    text = (ROOT / "config" / "figures.toml").read_text("utf-8")
    appearance = tomllib.loads(text)["figures"][scf.BY_POSITION_ID]
    assert "near_cognate_amino_acids" not in appearance and "min_backgrounds" not in appearance
    assert not [key for key in appearance if key.startswith("box_")]
    assert "title" not in appearance


def test_stop_codons_run_tga_tag_taa_and_the_brackets_keep_their_pairs() -> None:
    assert scf.STOP_CODONS == ("TGA", "TAG", "TAA")
    rows = scf.position_comparisons(_single(40))
    assert [(r["a"], r["b"]) for r in rows[:3]] == [("TAA", "TAG"), ("TAG", "TGA"), ("TAA", "TGA")]
    spec = _spec_dict()
    panel = spec["vconcat"][0]["hconcat"][0]
    rules = [l for l in panel["layer"] if _marks(l)["type"] == "rule" and "x2" in l["encoding"] and _rows(spec, l) and "x2" in _rows(spec, l)[0]]
    spans = sorted(
        (r["x"], r["x2"]) for l in rules for r in _rows(spec, l)[:1]
    )
    inset = 0.04
    assert spans == pytest.approx([(0 + inset, 1 - inset), (0 + inset, 2 - inset), (1 + inset, 2 - inset)])
