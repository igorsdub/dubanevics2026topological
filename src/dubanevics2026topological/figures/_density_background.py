"""Grey hexagon density of all sequences behind the fitness-against-SE scatter panels.

Figure 6 (``peak_uncertainty``) and Supplementary S17 (``stop_codon_fitness_grid``) draw
every measured sequence as a hexagon density instead of a point cloud: the fine hexagonal
bin of ``_hexbin.py``, counted on the panel's pixel box over the figure's fixed axis
domains, coloured on a logarithmic count scale from one sequence (light grey) to the
busiest hexagon (dark grey), the Papkou agreement figure's bin colours
(``AGREEMENT_BIN_LIGHT`` and ``AGREEMENT_BIN_DARK``). The colour bar is a horizontal
bar drawn from pixel-positioned marks, titled ``Sequences``, so it can stand in a legend
row under a grid of panels.
"""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl

from ._branch_count_style import count_tick_label
from ._hexbin import hexagon_marks, hexbin_counts
from .palette import AGREEMENT_BIN_DARK, AGREEMENT_BIN_LIGHT

DEFAULT_HEXBIN_BINS = 70
DEFAULT_BAR_LENGTH = 140
DEFAULT_BAR_HEIGHT = 10
BAR_TITLE = "Sequences"
# The tick values a bar may carry; those not above the largest hexagon count are drawn.
BAR_TICKS = (1, 10, 100, 1000, 10000)


def density_bins(
    frame: pl.DataFrame,
    *,
    x: str,
    y: str,
    x_domain: list[float],
    y_domain: list[float],
    size: int,
    bins_across: int = DEFAULT_HEXBIN_BINS,
) -> tuple[pl.DataFrame, float]:
    """Hexagon bins of ``frame[x]``, ``frame[y]`` on a square ``size`` px panel.

    Rows with a non-finite value or outside the two domains are not counted (the panel
    shows nothing outside them). Returns ``(bins, radius_px)`` as ``hexbin_counts``.
    """
    xs = frame[x].cast(pl.Float64).to_numpy()
    ys = frame[y].cast(pl.Float64).to_numpy()
    inside = (
        np.isfinite(xs)
        & np.isfinite(ys)
        & (xs >= x_domain[0])
        & (xs <= x_domain[1])
        & (ys >= y_domain[0])
        & (ys <= y_domain[1])
    )
    return hexbin_counts(
        xs[inside],
        ys[inside],
        x_domain=(x_domain[0], x_domain[1]),
        y_domain=(y_domain[0], y_domain[1]),
        width=size,
        height=size,
        bins_across=bins_across,
    )


def count_maximum(bins: pl.DataFrame) -> int:
    """The busiest hexagon's count (1 for an empty panel)."""
    return int(bins["n_genotypes"].max()) if bins.height else 1


def bar_tick_values(count_max: float) -> list[int]:
    """1, 10, 100, ... up to the largest power of ten not above ``count_max``."""
    return [value for value in BAR_TICKS if value <= max(1.0, count_max)]


def density_layer(
    bins: pl.DataFrame,
    radius: float,
    *,
    x_field: str,
    y_field: str,
    x_scale: alt.Scale,
    y_scale: alt.Scale,
    x_title: str,
    y_title: str,
    x_axis: Any,
    y_axis: Any,
    count_max: float,
) -> alt.Chart:
    """One filled grey hexagon per bin, clipped to the panel, on the logarithmic count scale.

    The colour domain is 1 to ``count_max`` (the same for every panel of a figure, so one
    bar serves them all); the colour channel carries no legend.
    """
    top = max(float(count_max), 2.0)
    color = alt.Color(
        "n_genotypes:Q",
        title=BAR_TITLE,
        scale=alt.Scale(
            type="log", domain=[1.0, top], range=[AGREEMENT_BIN_LIGHT, AGREEMENT_BIN_DARK], clamp=True
        ),
        legend=None,
    )
    return hexagon_marks(
        bins,
        radius_px=radius,
        x_field=x_field,
        y_field=y_field,
        x_scale=x_scale,
        y_scale=y_scale,
        x_title=x_title,
        y_title=y_title,
        color=color,
        x_axis=x_axis,
        y_axis=y_axis,
        clip=True,
    )


def _lerp_colour(t: float) -> str:
    """The count scale's colour at ``t`` in [0, 1] (light to dark), as ``#rrggbb``."""
    low = [int(AGREEMENT_BIN_LIGHT[i : i + 2], 16) for i in (1, 3, 5)]
    high = [int(AGREEMENT_BIN_DARK[i : i + 2], 16) for i in (1, 3, 5)]
    out = [round(a + (b - a) * t) for a, b in zip(low, high, strict=True)]
    return "#{:02x}{:02x}{:02x}".format(*out)


def bar_width(appearance: dict[str, Any], font_size: float) -> float:
    """Width in px of the bar block: the bold title, the gap and the gradient."""
    char_width = float(appearance.get("legend_char_width", 0.6))
    gap = float(appearance.get("density_bar_title_gap", 12))
    length = float(appearance.get("density_bar_length", DEFAULT_BAR_LENGTH))
    return len(BAR_TITLE) * font_size * char_width + gap + length


def bar_height(appearance: dict[str, Any], font_size: float, tick_font: float) -> float:
    """Height in px of a legend row that carries the bar (title line, gradient, tick labels)."""
    thickness = float(appearance.get("density_bar_height", DEFAULT_BAR_HEIGHT))
    centre = font_size / 2 + 2
    return centre + thickness / 2 + 3 + tick_font + 2


def bar_layers(
    appearance: dict[str, Any],
    *,
    x: float,
    y: float,
    count_max: float,
    font_size: float,
    tick_font: float,
) -> list[alt.Chart]:
    """The horizontal colour bar at pixel ``(x, y)``: bold title, gradient, tick labels below.

    ``y`` is the centre line of the title and the gradient. The gradient runs from one
    sequence (left, light grey) to ``count_max`` (right, dark grey) on a logarithmic
    scale, so the tick labels 1, 10, 100 (and 1000 only if reached) stand at their log
    positions under it.
    """
    char_width = float(appearance.get("legend_char_width", 0.6))
    gap = float(appearance.get("density_bar_title_gap", 12))
    length = float(appearance.get("density_bar_length", DEFAULT_BAR_LENGTH))
    thickness = float(appearance.get("density_bar_height", DEFAULT_BAR_HEIGHT))
    top = max(float(count_max), 2.0)
    left = x + len(BAR_TITLE) * font_size * char_width + gap
    stops = [{"offset": k / 20, "color": _lerp_colour(k / 20)} for k in range(21)]
    layers: list[alt.Chart] = [
        alt.Chart(alt.Data(values=[{"label": BAR_TITLE}]))
        .mark_text(align="left", baseline="middle", fontSize=font_size, fontWeight="bold")
        .encode(x=alt.value(x), y=alt.value(y), text="label:N"),
        alt.Chart(alt.Data(values=[{}])).mark_rect(
            x=left + length / 2,
            y=y,
            width=length,
            height=thickness,
            color=alt.Gradient(gradient="linear", stops=stops, x1=0, y1=0, x2=1, y2=0),
        ),
    ]
    for value in bar_tick_values(top):
        position = left + length * math.log10(value) / math.log10(top)
        layers.append(
            alt.Chart(alt.Data(values=[{"label": count_tick_label(value)}]))
            .mark_text(align="center", baseline="top", fontSize=tick_font)
            .encode(x=alt.value(position), y=alt.value(y + thickness / 2 + 3), text="label:N")
        )
    return layers
