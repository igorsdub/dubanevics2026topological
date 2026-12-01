"""The panel-letter helper shared by the main-text figures."""

from __future__ import annotations

import altair as alt
import pytest

from dubanevics2026topological.figures._panel_letters import (
    panel_letter_layer,
    panel_letters,
    pin_y_axis_title,
    with_panel_letter,
    y_title_left_edge,
)


def test_letters_run_a_to_z_in_order():
    assert panel_letters(0) == []
    assert panel_letters(4) == ["A", "B", "C", "D"]
    assert len(panel_letters(26)) == 26
    with pytest.raises(ValueError):
        panel_letters(27)


def test_the_letter_is_bold_upright_uppercase_above_the_top_left_corner():
    spec = panel_letter_layer("B", {}).to_dict()
    assert spec["data"]["values"] == [{"letter": "B"}]
    mark = spec["mark"]
    assert mark["type"] == "text"
    assert mark["fontWeight"] == "bold" and mark["fontStyle"] == "normal"
    assert mark["align"] == "left" and mark["baseline"] == "bottom"
    assert mark["dx"] < 0 and mark["dy"] < 0 and mark["clip"] is False
    assert spec["encoding"]["x"] == {"value": 0}
    assert spec["encoding"]["y"] == {"value": 0}


def test_size_weight_and_offsets_come_from_the_rendering_table():
    mark = panel_letter_layer(
        "A",
        {
            "panel_letter_font_size": 22,
            "panel_letter_font_weight": "normal",
            "panel_letter_dx": -9,
            "panel_letter_dy": -7,
        },
    ).to_dict()["mark"]
    # dx is the pinned y-axis title's left edge (-64 - 0.95 * 15) plus the nudge.
    assert (mark["fontSize"], mark["fontWeight"], mark["dy"]) == (22, "normal", -7)
    assert mark["dx"] == pytest.approx(y_title_left_edge({}) - 9)


def test_the_letter_starts_at_the_left_edge_of_the_pinned_y_axis_title():
    rendering = {"panel_letter_axis_title_x": -80, "font_size": 20}
    assert y_title_left_edge(rendering) == pytest.approx(-80 - 0.95 * 20)
    mark = panel_letter_layer("A", rendering).to_dict()["mark"]
    assert mark["dx"] == pytest.approx(y_title_left_edge(rendering))
    pinned = pin_y_axis_title(
        alt.Chart(alt.Data(values=[{"y": 1}])).mark_point().encode(y="y:Q"), rendering
    ).to_dict()
    assert pinned["config"]["axisLeft"]["titleX"] == -80


def test_an_explicit_dx_replaces_the_axis_title_anchor():
    mark = panel_letter_layer("C", {}, dx=-30).to_dict()["mark"]
    assert mark["dx"] == -30


def test_the_shipped_configuration_declares_the_letter_style():
    import tomllib
    from pathlib import Path

    config = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "config/figures.toml").read_text(
            encoding="utf-8"
        )
    )["rendering"]
    for key in (
        "panel_letter_font_size",
        "panel_letter_font_weight",
        "panel_letter_dx",
        "panel_letter_dy",
        "panel_letter_axis_title_x",
    ):
        assert key in config
    assert config["panel_letter_font_size"] == 27
    assert config["main_stop_codon_legend_label"] == "≥1 stop"


@pytest.mark.parametrize("bad", ["", "a", "AB", "1"])
def test_a_letter_is_one_uppercase_letter(bad):
    with pytest.raises(ValueError):
        panel_letter_layer(bad, {})


def test_with_panel_letter_layers_the_letter_over_the_chart_and_keeps_its_title():
    chart = (
        alt.Chart(alt.Data(values=[{"x": 1, "y": 2}]))
        .mark_point()
        .encode(x="x:Q", y="y:Q")
        .properties(width=100, height=80, title=alt.TitleParams("Heading"))
    )
    layered = with_panel_letter(chart, "C", {}).to_dict()
    assert len(layered["layer"]) == 2
    assert layered["title"]["text"] == "Heading"
    assert layered["width"] == 100 and layered["height"] == 80
