"""PNAS-style panel letters for the main-text figures.

One bold, upright, uppercase letter ("A", "B", ...) stands at the top of a panel, a few
pixels above its plotting area's top edge. Every figure draws it through this module, so
the letters are identical everywhere. Settings live under ``[rendering]`` in
``config/figures.toml``: ``panel_letter_font_size``, ``panel_letter_font_weight``,
``panel_letter_dy`` (baseline above the top edge), ``panel_letter_axis_title_x`` and
``panel_letter_dx`` (see below).

Horizontally the letter is left-aligned with the y-axis title of its panel, which is the
figure's far-left edge. A main render pins that title at ``panel_letter_axis_title_x``
pixels from the plotting area's left edge (``pin_y_axis_title``), so the title's left
edge is known from the settings instead of from Vega's label measurements, and the
letter is placed at that same edge (``y_title_left_edge``). ``panel_letter_dx`` is an
extra nudge on top, zero as shipped.

The letter is a text mark placed with pixel value channels, so it needs no data scale
and never moves the panel's axes; Vega-Lite grows the canvas to hold it.
"""

from __future__ import annotations

from collections.abc import Mapping
from string import ascii_uppercase
from typing import Any

import altair as alt

DEFAULT_FONT_SIZE = 27
DEFAULT_FONT_WEIGHT = "bold"
# Pixels from the plotting area's top-left corner; negative moves left (dx) or up (dy).
DEFAULT_DX = 0
DEFAULT_DY = -4
# Where a main render pins the y-axis title (the anchor Vega-Lite's ``titleX`` takes).
DEFAULT_AXIS_TITLE_X = -64
# A rotated axis title's text starts this many font heights left of its ``titleX`` (the
# baseline shift Vega applies plus the glyphs' ascent; measured in a Vega render).
TITLE_EDGE_EM = 0.95


# Cap height of the figures' sans-serif faces (Arial, Liberation Sans), in font sizes.
CAP_HEIGHT_EM = 0.716


def top_aligned_dy(
    rendering: Mapping[str, Any], *, baseline: float, font_size: float
) -> float:
    """Baseline offset (pixels from the plot top, down positive) that top-aligns a letter.

    ``baseline`` and ``font_size`` are those of the text the letter stands beside (its
    alphabetic baseline); the letter, drawn with ``baseline="alphabetic"``, has its
    capital tops line up with that text's capital tops.
    """
    size = float(rendering.get("panel_letter_font_size", DEFAULT_FONT_SIZE))
    return float(baseline) + CAP_HEIGHT_EM * (size - float(font_size))


def y_title_left_edge(rendering: Mapping[str, Any]) -> float:
    """Pixels from a plotting area's left edge to the left edge of its pinned y-axis title."""
    title_x = float(rendering.get("panel_letter_axis_title_x", DEFAULT_AXIS_TITLE_X))
    font = float(rendering.get("font_size", 15))
    return title_x - TITLE_EDGE_EM * font


def pin_y_axis_title(chart: Any, rendering: Mapping[str, Any]) -> Any:
    """``chart`` with every left axis title pinned where the panel letters expect it.

    Apply it to the finished, configured chart of a main render only; a titled twin keeps
    Vega-Lite's own title placement.
    """
    return chart.configure_axisLeft(
        titleX=float(rendering.get("panel_letter_axis_title_x", DEFAULT_AXIS_TITLE_X))
    )


def panel_letters(count: int) -> list[str]:
    """The first ``count`` panel letters in reading order (row-major), ``["A", "B", ...]``."""
    if count < 0 or count > len(ascii_uppercase):
        raise ValueError(f"Panel letters run A to Z; cannot label {count} panels.")
    return list(ascii_uppercase[:count])


def panel_letter_layer(
    letter: str,
    rendering: Mapping[str, Any],
    *,
    dx: float | None = None,
    dy: float | None = None,
    align: str = "left",
    baseline: str = "bottom",
) -> Any:
    """The text layer that draws ``letter`` above the top-left of its panel.

    The letter's left edge sits at the y-axis title's left edge
    (``y_title_left_edge``) plus ``panel_letter_dx``; ``dx`` (pixels from the plotting
    area's left edge) replaces that position for a letter that has another anchor,
    such as the one beside a heading; ``align="right"`` then ends the letter at ``dx``.
    ``dy`` replaces the baseline offset (``panel_letter_dy``, above the top edge) the
    same way. ``baseline="alphabetic"`` stands the letter on its dy line itself (the
    default ``"bottom"`` puts the line under the descender), as ``top_aligned_dy`` needs.
    """
    if len(letter) != 1 or letter not in ascii_uppercase:
        raise ValueError(f"A panel letter is one uppercase letter, not {letter!r}.")
    return (
        alt.Chart(alt.Data(values=[{"letter": letter}]))
        .mark_text(
            align=align,
            baseline=baseline,
            fontSize=int(rendering.get("panel_letter_font_size", DEFAULT_FONT_SIZE)),
            fontWeight=rendering.get("panel_letter_font_weight", DEFAULT_FONT_WEIGHT),
            fontStyle="normal",
            dx=(
                y_title_left_edge(rendering)
                + float(rendering.get("panel_letter_dx", DEFAULT_DX))
                if dx is None
                else float(dx)
            ),
            dy=(
                float(rendering.get("panel_letter_dy", DEFAULT_DY))
                if dy is None
                else float(dy)
            ),
            clip=False,
        )
        .encode(x=alt.value(0), y=alt.value(0), text="letter:N")
    )


def with_panel_letter(chart: Any, letter: str, rendering: Mapping[str, Any]) -> Any:
    """``chart`` with its panel letter layered on top; a title on ``chart`` is kept."""
    title = getattr(chart, "title", alt.Undefined)
    layered = alt.layer(chart, panel_letter_layer(letter, rendering))
    if title is not alt.Undefined and title is not None:
        layered = layered.properties(title=title)
    return layered
