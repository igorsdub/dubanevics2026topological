from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from _figure_labels import SENTINEL, label_quantities, scan_values, spec_text

from dubanevics2026topological.analysis import (
    bootstrap_band_quantile_scan as scan_module,
)
from dubanevics2026topological.figures import bootstrap_band_quantile_scan as fig
from dubanevics2026topological.simplification import bootstrap_smoothed_tree as stage

PERSISTENCE = [0.2, 0.5, 0.65, 0.9, 1.5]
SCAN = pl.DataFrame(
    {
        "q": [0.0, 0.5, 0.95, 1.0],
        "c": [0.1, 0.3, 0.45, 0.5],
        "surviving_peaks": [4, 3, 1, 1],
    }
)


def _payload(scan=SCAN):
    cached = SimpleNamespace(
        summary={"settings": {"band_quantile": 0.95, "n_replicates": 1000, "seed": 7}},
        hills=pl.DataFrame({"nominal_persistence": PERSISTENCE}),
    )
    return {
        "bootstrap_smoothed": cached,
        "band_quantile_scan": scan,
        "survival": scan_module.survival_curve(PERSISTENCE),
        "manuscript_quantities": label_quantities(scan_values(scan)),
    }


def _settings(**extra):
    return {"figures": {"figures": {fig.FIGURE_ID: dict(extra)}}}


def _spec(**extra):
    chart = fig.build_bootstrap_band_quantile_scan_figure(
        _payload(), _settings(**extra)
    )
    return chart.to_dict()


def _layer(spec, kind):
    return next(
        layer
        for layer in spec["layer"]
        if (layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"])
        == kind
    )


def _data(spec, layer):
    return spec["datasets"][layer["data"]["name"]][0]


def test_step_after_line_shading_and_marker() -> None:
    spec = _spec()
    assert _layer(spec, "line")["mark"]["interpolate"] == "step-after"
    rect = _layer(spec, "rect")
    data = _data(spec, rect)
    assert data["tau"] == pytest.approx(0.2) and data["tau_end"] == pytest.approx(1.0)
    assert rect["mark"]["clip"] is True
    rule_data = _data(spec, _layer(spec, "rule"))
    assert rule_data["tau"] == pytest.approx(0.9)
    assert rule_data["surviving_peaks"] == 1
    # The marker names the registry's numbers, never the scan's own (0.95, 0.9, 1).
    assert rule_data["label"] == (
        f"{SENTINEL['bootstrap.persistence_threshold.value']}, "
        f"{SENTINEL['bootstrap.candidate.after_band_rule.peak_count']} peaks"
    )


def test_x_domain_reaches_tau_high_and_total_is_the_hill_count() -> None:
    line = _layer(_spec(tau_axis_max=0.4), "line")
    assert line["encoding"]["x"]["scale"]["domain"] == [0, 1.0]
    assert line["encoding"]["y"]["scale"]["domain"] == [0, len(PERSISTENCE)]


def test_top_axis_ticks_interpolate_the_scan() -> None:
    ticks = fig.top_axis_ticks(SCAN, [0.0, 0.25, 1.0])
    assert ticks["tau"].to_list() == pytest.approx([0.2, 0.4, 1.0])
    assert ticks["label"].to_list() == ["0", "0.25", "1"]


def _marks(spec, kind):
    return [
        layer
        for layer in spec["layer"]
        if (layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"])
        == kind
    ]


def test_top_axis_quantiles_use_the_configured_band_quantile() -> None:
    assert fig.top_axis_quantiles({}, 0.95) == [0.0, 0.5, 0.95, 1.0]
    assert fig.top_axis_quantiles({}, 0.9) == [0.0, 0.5, 0.9, 1.0]
    custom = {"top_axis_quantiles": [1.0, "band_quantile", 0.0, 0.95]}
    assert fig.top_axis_quantiles(custom, 0.95) == [0.0, 0.95, 1.0]  # no repeat, ascending


def test_top_axis_ticks_sit_at_twice_the_radius_of_each_band_quantile() -> None:
    quantiles = fig.top_axis_quantiles({}, 0.95)
    ticks = fig.top_axis_ticks(SCAN, quantiles)
    assert ticks["q"].to_list() == [0.0, 0.5, 0.95, 1.0]
    assert ticks["tau"].to_list() == pytest.approx([2 * 0.1, 2 * 0.3, 2 * 0.45, 2 * 0.5])
    assert ticks["label"].to_list() == ["0", "0.5", "0.95", "1"]
    run = fig.scan_run(
        SCAN, None, {"band_quantile": 0.95, "n_replicates": 1000, "seed": 7}, 5
    )
    # The first and last ticks are the shaded interval's edges; the band quantile's tick
    # is the dashed marker.
    assert ticks["tau"][0] == pytest.approx(run["tau_low"])
    assert ticks["tau"][-1] == pytest.approx(run["tau_high"])
    assert ticks["tau"][2] == pytest.approx(run["tau_star"])


def test_the_top_axis_is_one_rule_with_ticks_labels_and_a_title_above_the_plot() -> None:
    spec = _spec(top_tick_length=6)
    rules = _marks(spec, "rule")
    assert len(rules) == 2  # the dashed marker and the axis line
    marker, axis = rules
    assert marker["mark"].get("strokeDash")
    (axis_data,) = spec["datasets"][axis["data"]["name"]]
    # One line spanning exactly the shaded interval, above the plot's top edge.
    assert axis_data["tau"] == pytest.approx(0.2) and axis_data["tau_end"] == pytest.approx(1.0)
    assert axis["mark"]["clip"] is False
    assert axis["encoding"]["y"]["value"] < 0
    tick = _layer(spec, "tick")
    assert tick["mark"]["clip"] is False and tick["mark"]["size"] == 6
    rows = spec["datasets"][tick["data"]["name"]]
    assert [row["tau"] for row in rows] == pytest.approx([0.2, 0.6, 0.9, 1.0])
    assert [row["label"] for row in rows] == ["0", "0.5", "0.95", "1"]
    # The tick at the band quantile is on the dashed marker.
    assert rows[2]["tau"] == pytest.approx(_data(spec, marker)["tau"])
    texts = _marks(spec, "text")
    labels = next(
        layer for layer in texts if layer["encoding"].get("y", {}).get("field") == "label_y"
    )
    assert spec["datasets"][labels["data"]["name"]] == rows
    title = next(
        layer for layer in texts if layer["encoding"].get("text", {}).get("field") == "title"
    )
    (title_row,) = spec["datasets"][title["data"]["name"]]
    assert title_row["title"] == "Band quantile"
    assert "q = " not in title_row["title"]  # the glossary writes "band quantile", never a symbol
    # The title clears the labels, which clear the ticks, all above the axis line.
    label_levels = [row["label_y"] for row in spec["datasets"][labels["data"]["name"]]]
    assert title["encoding"]["y"]["value"] < min(label_levels) < axis["encoding"]["y"]["value"]


def test_neighbouring_top_axis_labels_that_would_overlap_go_to_a_higher_row() -> None:
    rows = fig.top_axis_label_rows([0.0, 10.0, 200.0], ["0", "0.95", "1"], 15)
    assert rows == [0, 1, 0]
    assert fig.top_axis_label_rows([0.0, 100.0, 200.0], ["0", "0.5", "1"], 15) == [0, 0, 0]


def test_top_axis_ticks_range_and_grid_errors() -> None:
    with pytest.raises(ValueError, match="within the scanned range"):
        fig.top_axis_ticks(SCAN, [1.5])
    with pytest.raises(ValueError, match="within the scanned range"):
        fig.top_axis_ticks(SCAN, [-0.1])
    with pytest.raises(ValueError, match="strictly increasing"):
        fig.top_axis_ticks(SCAN.reverse(), [0.5])
    with pytest.raises(ValueError, match="non-decreasing"):
        fig.top_axis_ticks(SCAN.with_columns(pl.col("c").reverse()), [0.5])


def test_text_names_the_quantities_in_words_and_never_half_band() -> None:
    text = json.dumps(_spec(), ensure_ascii=False)
    assert "half band" not in text.lower()
    # The subtitle wraps by width, so a phrase can break across two lines: compare the
    # subtitle lines joined as one sentence.
    spec = _spec()
    joined = " ".join(spec["title"]["subtitle"])
    assert "bootstrapped persistence threshold" in joined
    assert "band quantile" in text
    for symbol in ("τ", "tau =", "tau(q)", "2c", "q = "):
        assert symbol not in text


def test_the_subtitle_prints_the_registry_numbers_as_given() -> None:
    quantities = label_quantities(scan_values(SCAN))
    chart = fig.build_bootstrap_band_quantile_scan_figure(
        {**_payload(), "manuscript_quantities": quantities}, _settings()
    ).to_dict()
    text = spec_text(chart)
    for key in (
        "bootstrap.draws",
        "bootstrap.seed",
        "bootstrap.persistence_threshold.value",
        "bootstrap.band_quantile",
        "bootstrap.candidate.after_band_rule.peak_count",
        "bootstrap.candidate.nominal.peak_count",
        "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_min",
        "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_max",
    ):
        assert SENTINEL[key] in text, key
    assert set(quantities.requested_keys) == {
        "bootstrap.draws",
        "bootstrap.seed",
        "bootstrap.persistence_threshold.value",
        "bootstrap.band_quantile",
        "bootstrap.candidate.after_band_rule.peak_count",
        "bootstrap.candidate.nominal.peak_count",
        "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_min",
        "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_max",
    }


def test_missing_band_quantile_grid_point_is_refused() -> None:
    payload = _payload(SCAN.filter(pl.col("q") != 0.95))
    with pytest.raises(ValueError, match="no grid point"):
        fig.build_bootstrap_band_quantile_scan_figure(payload, _settings())


def test_scan_row_at_band_quantile_matches_the_stage_rule() -> None:
    # bootstrap_smoothed_tree is checkpoint-fingerprinted, so it keeps its own
    # `nominal_persistence > two_c`; this pins the shared helper to that rule.
    draws = pl.DataFrame(
        {"condition": ["real"] * 5, "bottleneck": [0.1, 0.2, 0.3, 0.4, 0.5]}
    )
    two_c = 2.0 * stage.band_width(draws, 0.95)
    clears_band = np.asarray(PERSISTENCE) > two_c
    scan = scan_module.band_quantile_scan(draws, PERSISTENCE, [0.95])
    assert scan["surviving_peaks"][0] == int(clears_band.sum())
    assert scan["c"][0] == two_c / 2
    assert not scan_module.survives(two_c / 2 * 2, two_c / 2)


def test_band_quantile_must_lie_on_the_grid(tmp_path, monkeypatch) -> None:
    scan_module.require_on_grid(0.001, 0.95)
    with pytest.raises(ValueError, match="not on the grid"):
        scan_module.require_on_grid(0.1, 0.95)
    called = []
    monkeypatch.setattr(
        scan_module, "load_cached_bootstrap_smoothed_tree", lambda *_: called.append(1)
    )
    settings = {
        "analysis": {
            "bootstrap_band_quantile_scan": {"grid_step": 0.1},
            "bootstrap_smoothed_tree": {"band_quantile": 0.95},
        }
    }
    with pytest.raises(ValueError, match="not on the grid"):
        scan_module.compute_bootstrap_band_quantile_scan(
            settings, path=tmp_path / "a.parquet", survival_path=tmp_path / "b.parquet"
        )
    assert not called and not list(tmp_path.iterdir())


def test_single_run_figure_layer_order() -> None:
    # The figure layers, in order: (shade, line, rule, note, draw count, axis line,
    # ticks, tick labels, axis title). No point mark stands where the dashed rule meets the curve.
    spec = _spec()
    kinds = [
        layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"]
        for layer in spec["layer"]
    ]
    assert kinds[:4] == ["rect", "line", "rule", "text"]
    # then the draw-count note, then the band-quantile axis: line, ticks, labels, title
    assert kinds[4:] == ["text", "rule", "tick", "text", "text"]
    assert "point" not in kinds


def test_panel_is_the_shared_tree_size_with_no_grid() -> None:
    spec = _spec()
    assert (spec["width"], spec["height"]) == (420, 250)
    assert spec["config"]["axis"]["grid"] is False
    assert spec["config"]["view"]["strokeWidth"] == 0


def test_configured_top_axis_ticks_are_the_four_quantiles() -> None:
    import tomllib

    from dubanevics2026topological.analysis import ROOT

    with (ROOT / "config/figures.toml").open("rb") as stream:
        table = tomllib.load(stream)["figures"][fig.FIGURE_ID]
    assert table["top_axis_quantiles"] == [0.0, 0.5, "band_quantile", 1.0]
    assert table["draws_note_template"] == "{draws} bootstrap draws"
    assert "panel_width" not in table and "panel_height" not in table
    assert table["line_color"] == "#111111"  # black, not blue (ADR 0010)
    # The gap above the top axis is only the offset below the subtitle.
    assert table["title_offset"] <= 12
    assert table["top_tick_length"] > 0


def _shared_settings():
    import tomllib

    from dubanevics2026topological.analysis import ROOT

    return {"figures": tomllib.loads((ROOT / "config/figures.toml").read_text())}


def test_panel_and_font_sizes_are_those_of_the_linked_tree_figure() -> None:
    settings = _shared_settings()
    tables = settings["figures"]["figures"]
    rendering = settings["figures"]["rendering"]
    # The linked tree and the scan set no font size of their own: [rendering] rules.
    sizes = {"font_size", "heading_font_size", "subtitle_font_size", "legend_font_size"}
    assert not sizes & set(tables["linked_tree_persistence"])
    assert not sizes & set(tables[fig.FIGURE_ID])
    chart = fig.build_bootstrap_band_quantile_scan_figure(_payload(), settings)
    spec = chart.to_dict()
    assert (spec["width"], spec["height"]) == (
        rendering["tree_width"],
        rendering["tree_height"],
    )
    assert spec["config"]["axis"]["labelFontSize"] == rendering["font_size"]
    assert spec["config"]["axis"]["titleFontSize"] == rendering["font_size"]
    assert spec["config"]["title"]["fontSize"] == rendering["heading_font_size"]
    assert (
        spec["config"]["title"]["subtitleFontSize"] == rendering["subtitle_font_size"]
    )
    # Every text mark but the draw-count note (the marker note, the top tick labels and
    # the top axis title) is set at the axis font size.
    text_sizes = {
        layer["mark"]["fontSize"]
        for layer in spec["layer"]
        if isinstance(layer["mark"], dict)
        and layer["mark"]["type"] == "text"
        and layer["encoding"].get("text", {}).get("field") != "note"
    }
    assert text_sizes == {rendering["font_size"]}


def test_top_tick_label_rows_and_axis_title_clear_each_other_at_any_font_size() -> None:
    def levels(font_size):
        spec = _spec(font_size=font_size)
        labels = next(
            layer
            for layer in _marks(spec, "text")
            if layer["encoding"].get("y", {}).get("field") == "label_y"
        )
        title = next(
            layer
            for layer in _marks(spec, "text")
            if layer["encoding"].get("text", {}).get("field") == "title"
        )
        rows = sorted({r["label_y"] for r in spec["datasets"][labels["data"]["name"]]})
        return rows, title["encoding"]["y"]["value"]

    for font_size in (10, 15, 22):
        rows, title = levels(font_size)
        # y is negative above the plot: the rows are at least a text height apart and the
        # axis title clears the highest one.
        assert all(lower - upper >= font_size for lower, upper in zip(rows[1:], rows[:-1], strict=False))
        assert rows[0] - title >= font_size
        assert rows[-1] < 0


def test_subtitle_wraps_each_phrase_to_the_configured_width() -> None:
    wide = _spec(subtitle_wrap=200)["title"]["subtitle"]
    narrow = _spec(subtitle_wrap=30)["title"]["subtitle"]
    assert len(narrow) > len(wide)
    assert all(len(line) <= 30 for line in narrow)
    assert " ".join(narrow).split() == " ".join(wide).split()  # nothing is lost


def test_scan_config_sets_no_point_size_and_wraps_its_subtitle() -> None:
    table = _shared_settings()["figures"]["figures"][fig.FIGURE_ID]
    assert "point_size" not in table  # the point mark is gone
    assert table["subtitle_wrap"] > 0


def test_a_drawn_value_that_differs_from_the_registry_is_refused() -> None:
    exact = scan_values(SCAN)
    for key in (
        "bootstrap.persistence_threshold.value",
        "bootstrap.candidate.after_band_rule.peak_count",
        "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_min",
        "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_max",
    ):
        payload = {
            **_payload(),
            "manuscript_quantities": label_quantities({**exact, key: "123456"}),
        }
        with pytest.raises(ValueError, match=rf"registry {key}.*stale"):
            fig.build_bootstrap_band_quantile_scan_figure(payload, _settings())


def test_the_registry_text_is_compared_exactly_not_by_its_rounded_display() -> None:
    exact = scan_values(SCAN)
    key = "bootstrap.persistence_threshold.value"
    nearly = {**exact, key: repr(float(exact[key]) + 1e-12)}
    payload = {**_payload(), "manuscript_quantities": label_quantities(nearly)}
    with pytest.raises(ValueError, match="differs"):
        fig.build_bootstrap_band_quantile_scan_figure(payload, _settings())


# -- the draw-count note -------------------------------------------------------------


def _note(spec):
    return [
        spec["datasets"][layer["data"]["name"]][0]["note"]
        for layer in _marks(spec, "text")
        if layer["encoding"].get("text", {}).get("field") == "note"
    ]


def _payload_without_draws():
    payload = _payload()
    payload["bootstrap_smoothed"].summary["settings"].pop("n_replicates")
    return payload


def test_the_single_figure_prints_the_draw_count_in_its_top_right_corner() -> None:
    spec = _spec()
    assert _note(spec) == [f"{SENTINEL['bootstrap.draws']} bootstrap draws"]
    layer = next(
        layer
        for layer in _marks(spec, "text")
        if layer["encoding"].get("text", {}).get("field") == "note"
    )
    assert layer["mark"]["align"] == "right" and layer["mark"]["baseline"] == "top"
    assert layer["encoding"]["x"] == {"value": 420} and layer["encoding"]["y"] == {"value": 0}


def test_the_draw_count_template_is_a_setting() -> None:
    assert _note(_spec(draws_note_template="n = {draws}")) == [f"n = {SENTINEL['bootstrap.draws']}"]


def test_a_scan_without_a_recorded_draw_count_has_no_note_and_does_not_fail() -> None:
    chart = fig.build_bootstrap_band_quantile_scan_figure(
        _payload_without_draws(), _settings()
    )
    assert _note(chart.to_dict()) == []
