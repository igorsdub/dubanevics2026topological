"""Fitness of the sequences with exactly one stop codon, by stop codon and codon position.

Supplementary S16 (``stop_codon_fitness_by_position``): the growth-rate table's sequences
whose ``stop_codon_count`` is 1 (9 nt = 3 codons), and the peaks of the published-threshold
(Papkou et al. 2023) tree among them. The question: TAG is the only stop codon with a
read-through signal (a higher fitness tail), yet the stop-carrying peaks of the published
tree carry TAA and TGA about as often as TAG.

One panel per codon position, x the stop codon (TGA, TAG, TAA), y fitness (one shared y axis, on the
left panel only). Each codon has its sequences as a jittered strip (a true beeswarm is
not feasible at about 3,700 points per group): stop-codon crimson dots at 0.3 opacity, no
median mark. Its peaks are filled crimson triangles (the persistence diagrams' stop-codon
opacity, ``stop_codon_tree_opacity``) with no outline, drawn on top of the dots.
The panel headers name the amino-acid position of the codon (``first_amino_acid_position``
plus its index). Above the groups, pairwise two-sided Mann-Whitney U tests with Holm-adjusted
p-values across all nine comparisons. Under the panels: one legend row (peak triangle,
dashed published threshold). The figure carries no title: the footer explains the p-values.

Nothing here refits a growth rate or recomputes a peak: the peaks are the leaf table of
the published variant of the four-graph comparisons. The codon and its position come from
the DNA sequence (``single_stop``).
"""

from __future__ import annotations

import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu

from ..labels import PAPKOU_THRESHOLD, graph_label
from ._charts import _arial_text_width
from ._density_background import (
    DEFAULT_HEXBIN_BINS,
    bar_height,
    bar_layers,
    bar_width,
    count_maximum,
    density_bins,
    density_layer,
)
from ._count_labels import count_label_text, fixed_label_text
from ._four_graphs import PANELS
from ._leaf_data import fitness_axis
from .palette import (
    EMPHASIS_BLACK,
    INK_GREY,
    STOP_CODON_CRIMSON,
    THRESHOLD_GREY,
)

BY_POSITION_ID = "stop_codon_fitness_by_position"
GRID_ID = "stop_codon_fitness_grid"
# Panel size, fonts and axis styling follow Figure 6; each figure's own table wins.
STYLE_SOURCE = "peak_uncertainty"

# Left to right by strength: TGA < TAG < TAA.
STOP_CODONS = ("TGA", "TAG", "TAA")
# The symbol of each stop codon in a translated amino-acid sequence of this repository
# (the alphabet keeps the three stop codons apart). A figure may not import product code
# from ``analysis``; a test keeps this equal to ``analysis/codon_entropy_populations.py``
# (``_STOP_TRANSLATION``) and ``rawdata/make_raw.py`` (``STOP_SYMBOLS``).
STOP_CODON_SYMBOLS = {"TAA": "%", "TAG": "^", "TGA": "&"}
POSITIONS = (1, 2, 3)
# The tree whose peaks are drawn: the published-threshold graph, no FDR.
PUBLISHED_VARIANT = PANELS["published"][0]
# Pairs of stop codons compared inside a panel, in drawing order.
PAIRS = (("TAA", "TAG"), ("TAG", "TGA"), ("TAA", "TGA"))
# The footer of the figure: all explanatory text, one line per sentence (the figure has no title).
FOOTER_LINES = (
    "p-values: two-sided Mann\u2013Whitney U test between stop codons within each amino-acid position, Holm-adjusted across the nine comparisons.",
)
FITNESS_AXIS_TITLE = "Fitness (WT = 0)"
STOP_STRENGTH_TEXT = "Stop codon strength: TGA < TAG < TAA"
# Amino-acid position of the first mutated codon (the landscape's three codons are residues
# 26, 27 and 28); the figure's config key ``first_amino_acid_position`` overrides it.
FIRST_AMINO_ACID_POSITION = 26


# -- classification ----------------------------------------------------------------------


def single_stop(sequence: str) -> tuple[str, int] | None:
    """``(stop codon, codon position)`` of a sequence with exactly one stop codon, else ``None``.

    The sequence is read in codons of three nucleotides; the position counts from 1.
    A sequence with no stop codon or with two or more is not single-stop.
    """
    codons = [sequence[start : start + 3] for start in range(0, len(sequence) - 2, 3)]
    found = [(codon, index + 1) for index, codon in enumerate(codons) if codon in STOP_CODONS]
    return found[0] if len(found) == 1 else None


def single_stop_sequences(growth_rates: pl.DataFrame) -> pl.DataFrame:
    """The sequences with ``stop_codon_count == 1``: ``dna_sequence``, ``fitness``, ``se``,
    ``stop_codon`` and ``position``; finite fitness and SE only.

    The codon and its position are read from ``dna_sequence``. A row whose count says one
    stop but whose sequence has none or several is a data error and stops the figure.
    """
    missing = sorted(
        {"dna_sequence", "s", "se_pooled", "stop_codon_count"} - set(growth_rates.columns)
    )
    if missing:
        raise ValueError(f"Growth-rate table is missing columns: {missing}.")
    rows = growth_rates.filter(pl.col("stop_codon_count") == 1).select(
        pl.col("dna_sequence").cast(pl.String),
        pl.col("s").cast(pl.Float64).alias("fitness"),
        pl.col("se_pooled").cast(pl.Float64).alias("se"),
    )
    rows = rows.filter(pl.col("fitness").is_finite() & pl.col("se").is_finite())
    parsed = [single_stop(sequence) for sequence in rows["dna_sequence"].to_list()]
    if any(item is None for item in parsed):
        bad = [s for s, item in zip(rows["dna_sequence"], parsed, strict=True) if item is None]
        raise ValueError(
            f"stop_codon_count is 1 but the sequence does not hold exactly one stop codon: {bad[:3]}."
        )
    return rows.with_columns(
        pl.Series("stop_codon", [item[0] for item in parsed], dtype=pl.String),
        pl.Series("position", [item[1] for item in parsed], dtype=pl.Int64),
    )


def peak_sequences_of(comparisons: dict[str, Any]) -> list[str]:
    """DNA sequences of the published-threshold tree's peaks, from the four-graph payload."""
    try:
        leaves = comparisons["panels"][PUBLISHED_VARIANT]["leaf_tables"].leaves
    except KeyError as error:
        raise ValueError(f"The four-graph payload lacks the {PUBLISHED_VARIANT!r} leaves.") from error
    return leaves["peak_sequence"].cast(pl.String).to_list()


def with_peak_flag(single: pl.DataFrame, peak_sequences: list[str]) -> pl.DataFrame:
    """``single`` with a Boolean ``is_peak``: the sequence is a peak of the published tree.

    Peaks that are not single-stop sequences are not in ``single`` and are not drawn.
    """
    return single.with_columns(pl.col("dna_sequence").is_in(set(peak_sequences)).alias("is_peak"))


# -- statistics --------------------------------------------------------------------------


def mann_whitney(x: Any, y: Any) -> tuple[float, float]:
    """``(U of x, two-sided p)`` of the Mann-Whitney U test (scipy, default method)."""
    result = mannwhitneyu(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), alternative="two-sided"
    )
    p = float(result.pvalue)
    # Two samples that are each one constant value have no rank difference: p is 1, not nan.
    return float(result.statistic), 1.0 if math.isnan(p) else p


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order (each capped at 1)."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def position_comparisons(single: pl.DataFrame) -> list[dict[str, Any]]:
    """The pairwise tests of every codon position, Holm-adjusted across all of them.

    One row per (position, pair): ``position``, ``a``, ``b``, ``n_a``, ``n_b``, ``u``,
    ``p`` and ``p_holm``. A pair with an empty group is not testable: ``p`` and ``p_holm``
    are ``None`` and it does not count in the Holm family (nine comparisons on real data).
    """
    rows: list[dict[str, Any]] = []
    for position in POSITIONS:
        for a, b in PAIRS:
            xs = single.filter((pl.col("position") == position) & (pl.col("stop_codon") == a))[
                "fitness"
            ].to_numpy()
            ys = single.filter((pl.col("position") == position) & (pl.col("stop_codon") == b))[
                "fitness"
            ].to_numpy()
            row: dict[str, Any] = {
                "position": position,
                "a": a,
                "b": b,
                "n_a": int(xs.size),
                "n_b": int(ys.size),
                "u": None,
                "p": None,
                "p_holm": None,
            }
            if xs.size and ys.size:
                row["u"], row["p"] = mann_whitney(xs, ys)
            rows.append(row)
    tested = [row for row in rows if row["p"] is not None]
    for row, adjusted in zip(tested, holm_adjust([row["p"] for row in tested]), strict=True):
        row["p_holm"] = adjusted
    return rows


def p_label(p: float) -> str:
    """``p = 0.012``; below 0.001 it reads ``p < 0.001``."""
    return "p < 0.001" if p < 0.001 else f"p = {fixed_label_text(p, 3)}"



# -- shared pieces -----------------------------------------------------------------------


def _appearance(settings: dict[str, Any], figure_id: str) -> dict[str, Any]:
    tables = settings["figures"]["figures"]
    return {
        **settings["figures"].get("rendering", {}),
        **tables.get(STYLE_SOURCE, {}),
        **tables[figure_id],
    }


def peak_triangle_mark(appearance: dict[str, Any]) -> dict[str, Any]:
    """Mark properties of a stop-codon peak: a plain filled crimson triangle, no outline.

    The fill is the stop-codon crimson at the persistence diagrams' stop-codon opacity
    (``stop_codon_tree_opacity``); there is no stroke.
    The legend glyphs take the same properties.
    """
    return {
        "shape": "triangle-up",
        "filled": True,
        "size": int(appearance.get("peak_point_size", 60)),
        "fill": str(appearance.get("stop_codon_color", STOP_CODON_CRIMSON)),
        "fillOpacity": float(appearance.get("stop_codon_tree_opacity", 0.7)),
        "strokeWidth": 0,
    }


def _threshold(settings: dict[str, Any]) -> float:
    return float(settings["analysis"]["clamped"]["published_functional_threshold"])


# -- brackets ----------------------------------------------------------------------------


def _bracket_layers(
    comparisons: list[dict[str, Any]], x_scale: alt.Scale, axis: alt.Axis, appearance: dict[str, Any]
) -> list[Any]:
    """Pairwise brackets above the groups, in pixels above the plot, with their p-values.

    Neighbouring pairs share the lower level and the outer pair (TGA-TAA) stands above them.
    """
    level_gap = float(appearance.get("bracket_level_gap", 24))
    tick = float(appearance.get("bracket_tick", 6))
    inset = float(appearance.get("bracket_inset", 0.04))
    font = int(appearance.get("bracket_font_size", 12))
    index = {codon: i for i, codon in enumerate(STOP_CODONS)}
    layers: list[Any] = []
    for row in comparisons:
        if row["p_holm"] is None:
            continue
        low, high = sorted((index[row["a"]], index[row["b"]]))
        left, right = low + inset, high - inset
        level = 0 if high - low == 1 else 1
        y = -(8 + level * level_gap)
        x_enc = alt.X("x:Q", scale=x_scale, axis=axis, title=None)
        data = alt.Data(values=[{"x": left, "x2": right}])
        layers.append(
            alt.Chart(data)
            .mark_rule(color=EMPHASIS_BLACK, strokeWidth=1, clip=False)
            .encode(x=x_enc, x2=alt.X2("x2:Q"), y=alt.value(y))
        )
        for edge in (left, right):
            layers.append(
                alt.Chart(alt.Data(values=[{"x": edge}]))
                .mark_rule(color=EMPHASIS_BLACK, strokeWidth=1, clip=False)
                .encode(x=x_enc, y=alt.value(y), y2=alt.value(y + tick))
            )
        layers.append(
            alt.Chart(alt.Data(values=[{"x": (left + right) / 2}]))
            .mark_text(
                text=p_label(row["p_holm"]),
                baseline="bottom",
                align="center",
                dy=-2,
                fontSize=font,
                clip=False,
            )
            .encode(x=x_enc, y=alt.value(y))
        )
    return layers


def build_stop_codon_fitness_by_position_figure(
    payload: dict[str, Any], settings: dict[str, Any]
) -> alt.Chart:
    """One panel per codon position: strip and peaks per stop codon."""
    appearance = _appearance(settings, BY_POSITION_ID)
    single = with_peak_flag(single_stop_sequences(payload["growth_rates"]), payload["peak_sequences"])
    if single.is_empty():
        raise ValueError("No sequence has exactly one stop codon.")
    threshold = _threshold(settings)
    comparisons = position_comparisons(single)
    # One y axis for all three panels: the repository's fitness axis (outward-rounded
    # minimum, 0 and maximum of the plotted single-stop values as the only ticks, the
    # domain padded by ``fitness_padding_fraction``, 5 %), drawn on the left panel only.
    fitness = single["fitness"].to_numpy()
    y_domain, y_ticks = fitness_axis(float(fitness.min()), float(fitness.max()), appearance)
    # The Papkou threshold is a tick of its own at the dashed line, in three decimals as on
    # Figure 6 (d3's true minus), the other ticks in one.
    y_ticks = sorted({*y_ticks, threshold})
    y_scale = alt.Scale(domain=list(y_domain), nice=False, zero=False)
    y_title = str(appearance.get("fitness_axis_title", FITNESS_AXIS_TITLE))
    x_scale = alt.Scale(domain=[-0.6, len(STOP_CODONS) - 0.4], nice=False)
    size = int(appearance.get("panel_size", 300))
    jitter = float(appearance.get("jitter_width", 0.3))
    first_position = int(appearance.get("first_amino_acid_position", FIRST_AMINO_ACID_POSITION))
    rng = np.random.default_rng(int(appearance.get("jitter_seed", 20260101)))
    strip_color = str(appearance.get("stop_codon_color", STOP_CODON_CRIMSON))
    heading_font = int(appearance.get("heading_font_size", 18))
    # Vega measures a title's offset from the bounds of the panel's drawn content, and the
    # brackets (``clip=False``, above the plot) are part of those bounds: the offset is only
    # the space between the upper p-value line and the header, not the bracket height again.
    title_offset = int(appearance.get("bracket_title_clearance", 12))

    panels = []
    for column, position in enumerate(POSITIONS):
        groups = {
            codon: single.filter((pl.col("position") == position) & (pl.col("stop_codon") == codon))
            for codon in STOP_CODONS
        }
        labels = []
        for index, codon in enumerate(STOP_CODONS):
            peaks = int(groups[codon]["is_peak"].sum())
            lines = [
                f"{codon} ({STOP_CODON_SYMBOLS[codon]})",
                f"n = {count_label_text(groups[codon].height)}",
                f"{count_label_text(peaks)} {'peak' if peaks == 1 else 'peaks'}",
            ]
            labels.append((index, lines))
        label_expr = "".join(
            f"datum.value == {index} ? {lines!r} : " for index, lines in labels[:-1]
        ) + repr(labels[-1][1])
        axis = alt.Axis(
            values=list(range(len(STOP_CODONS))),
            labelExpr=label_expr,
            labelLineHeight=int(appearance.get("label_line_height", 18)),
            ticks=False,
            domain=False,
            grid=False,
            title=None,
        )
        x_enc = alt.X("x:Q", scale=x_scale, axis=axis, title=None)
        y_axis = (
            alt.Axis(
                values=y_ticks,
                labelExpr=(
                    f"format(datum.value, abs(datum.value - ({threshold!r})) < 1e-9 "
                    "? '.3f' : '.1f')"
                ),
                title=y_title,
                ticks=True,
                labels=True,
            )
            if column == 0
            else None
        )
        y_enc = alt.Y("fitness:Q", scale=y_scale, axis=y_axis, title=y_title if column == 0 else None)
        layers: list[Any] = []
        strips, peak_rows = [], []
        for index, codon in enumerate(STOP_CODONS):
            group = groups[codon]
            values = group["fitness"].to_numpy()
            if group.height:
                offsets = rng.uniform(-jitter, jitter, group.height)
                strips.extend(
                    {"x": round(index + float(o), 4), "fitness": round(float(v), 5)}
                    for o, v in zip(offsets, values, strict=True)
                )
            peak_values = group.filter(pl.col("is_peak"))["fitness"].to_numpy()
            peak_offsets = rng.uniform(-jitter / 2, jitter / 2, peak_values.size)
            peak_rows.extend(
                {"x": round(index + float(o), 4), "fitness": round(float(v), 5)}
                for o, v in zip(peak_offsets, peak_values, strict=True)
            )
        layers.append(
            alt.Chart(alt.Data(values=[{"fitness": threshold}]))
            .mark_rule(
                color=str(appearance.get("threshold_color", THRESHOLD_GREY)),
                strokeDash=[float(v) for v in appearance.get("threshold_dash", [5, 4])],
                strokeWidth=float(appearance.get("threshold_width", 1.2)),
                clip=True,
            )
            .encode(y=y_enc)
        )
        layers.append(
            alt.Chart(alt.Data(values=strips or [{"x": None, "fitness": None}]))
            .mark_circle(
                size=float(appearance.get("strip_point_size", 6)),
                color=strip_color,
                opacity=float(appearance.get("strip_opacity", 0.3)),
                clip=True,
            )
            .encode(x=x_enc, y=y_enc)
        )
        layers.append(
            alt.Chart(alt.Data(values=peak_rows or [{"x": None, "fitness": None}]))
            .mark_point(**peak_triangle_mark(appearance), clip=True)
            .encode(x=x_enc, y=y_enc)
        )
        layers.extend(
            _bracket_layers(
                [row for row in comparisons if row["position"] == position], x_scale, axis, appearance
            )
        )
        panels.append(
            alt.layer(*layers).properties(
                width=size,
                height=int(appearance.get("panel_height", size)),
                title=alt.TitleParams(
                    text=f"AA position {first_position + position - 1}",
                    anchor="middle",
                    fontSize=heading_font,
                    fontWeight="bold",
                    offset=title_offset,
                ),
            )
        )

    gap = int(appearance.get("panel_gap", 30))
    row = alt.hconcat(*panels, spacing=gap).resolve_scale(x="independent", y="shared")
    # The legend row and the footer take no panel width: both are centred or anchored on
    # the three plots (the y axis hangs left of the first).
    grid_width = len(POSITIONS) * size + (len(POSITIONS) - 1) * gap
    legend = _legend_row(
        appearance,
        font_size=int(appearance.get("font_size", 15)),
        grid_width=grid_width,
        entries=(
            (
                f"peak ({graph_label('published')})",
                "triangle-up",
                str(appearance.get("stop_codon_color", STOP_CODON_CRIMSON)),
                1.0,
            ),
            (
                PAPKOU_THRESHOLD,
                "dash",
                str(appearance.get("threshold_color", THRESHOLD_GREY)),
                1.0,
            ),
            (STOP_STRENGTH_TEXT, "text", EMPHASIS_BLACK, 1.0),
        ),
    )
    footer = _footer_layer(appearance, grid_width=grid_width)
    chart = alt.vconcat(
        row,
        legend,
        footer,
        spacing=int(appearance.get("legend_row_gap_below", 12)),
    )
    from .papkou_agreement import apply_density_style

    return apply_density_style(chart, appearance)


def _legend_row(
    appearance: dict[str, Any],
    *,
    grid_width: float,
    font_size: int,
    entries: tuple[tuple[str, str, str, float], ...],
) -> Any:
    """The row-1 legend on one line, left-aligned at the plot area's left edge.

    ``entries`` are ``(label, shape, colour, opacity)``: a point shape, ``"dash"`` (a short
    dashed line in the threshold rule's style) or ``"text"`` (the label alone). Glyphs stand
    ``legend_marker_gap`` px left of their label and entries ``legend_item_gap`` px apart;
    ``legend_char_width`` is the average glyph width as a fraction of the font size.
    """
    char_width = float(appearance.get("legend_char_width", 0.6))
    marker_gap = float(appearance.get("legend_marker_gap", 10))
    entry_gap = float(appearance.get("legend_item_gap", 28))
    marker_size = int(appearance.get("peak_point_size", 60))
    dash_length = float(appearance.get("legend_dash_length", 24))
    x = 0.0
    y = font_size / 2 + 2
    layers: list[Any] = []
    for label, shape, color, opacity in entries:
        data = alt.Data(values=[{"label": label}])
        extra = dash_length if shape == "dash" else 0.0
        lead = 0.0 if shape == "text" else marker_gap
        if shape == "dash":
            layers.append(
                alt.Chart(data)
                .mark_rule(
                    color=color,
                    opacity=opacity,
                    strokeDash=[float(v) for v in appearance.get("threshold_dash", [5, 4])],
                    strokeWidth=float(appearance.get("threshold_width", 1.2)),
                )
                .encode(x=alt.value(x), x2=alt.value(x + extra), y=alt.value(y))
            )
        elif shape == "triangle-up":
            layers.append(
                alt.Chart(data)
                .mark_point(**peak_triangle_mark(appearance))
                .encode(x=alt.value(x + marker_size**0.5 / 2), y=alt.value(y))
            )
        elif shape != "text":
            layers.append(
                alt.Chart(data)
                .mark_point(
                    shape=shape, filled=True, color=color, size=marker_size, opacity=opacity, strokeWidth=0
                )
                .encode(x=alt.value(x + marker_size**0.5 / 2), y=alt.value(y))
            )
        layers.append(
            alt.Chart(data)
            .mark_text(align="left", baseline="middle", fontSize=font_size)
            .encode(x=alt.value(x + lead + extra), y=alt.value(y), text="label:N")
        )
        x += lead + extra + len(label) * font_size * char_width + entry_gap
    return alt.layer(*layers).properties(width=int(grid_width), height=int(font_size + 4))


def _footer_layer(appearance: dict[str, Any], *, grid_width: float) -> Any:
    """The footer under the rows: the test and the assumptions of rows 2 and 3, small lines.

    The build's variant footer belongs to the Candidate figures and cannot carry a
    figure's own sentences, so the lines are a text mark of the figure itself, in the
    footer's style (``apply_figure_footer``: 11 px, regular weight, dark grey, left-aligned).
    It is in the main render and the titled twin alike.
    """
    font_size = int(appearance.get("footer_font_size", 11))
    line_height = font_size + 4
    lines = [{"text": text, "row": index + 0.5} for index, text in enumerate(FOOTER_LINES)]
    return (
        alt.Chart(alt.Data(values=lines))
        .mark_text(
            align="left",
            baseline="middle",
            fontSize=font_size,
            fontWeight="normal",
            color=str(appearance.get("footer_color", INK_GREY)),
        )
        .encode(
            x=alt.value(0),
            y=alt.Y("row:Q", scale=alt.Scale(domain=[0, len(lines)], range=[0, line_height * len(lines)]), axis=None),
            text="text:N",
        )
        .properties(width=int(grid_width), height=line_height * len(lines))
    )


# -- Supplementary S17: one panel per stop codon and codon position ----------------------


def wild_type_row(growth_rates: pl.DataFrame) -> dict[str, float] | None:
    """The wild type's ``{"standard_error", "raw_fitness"}``, or ``None``.

    Fitness is relative to the wild type, so the wild type is the one measured sequence
    whose fitness is exactly 0; with none or several the star is left out.
    """
    rows = growth_rates.filter(pl.col("s").cast(pl.Float64) == 0.0)
    if rows.height != 1 or not math.isfinite(float(rows["se_pooled"][0])):
        return None
    return {"standard_error": float(rows["se_pooled"][0]), "raw_fitness": 0.0}


def _grid_legend_in_panel(
    appearance: dict[str, Any], *, size: int, sequences: int, peaks: int
) -> list[Any]:
    """The panel's key, top right: a crimson circle ``stop sequences (N)`` and the
    crimson triangle ``stop peaks (N)``, one entry per line, labels left-aligned beside their glyph."""
    padding = float(appearance.get("legend_padding", 8))
    font = int(appearance.get("persistence_legend_font_size", appearance.get("legend_font_size", 13)))
    line = font + int(appearance.get("persistence_legend_line_gap", 4))
    glyph_gap = 14.0
    crimson = str(appearance.get("stop_codon_color", STOP_CODON_CRIMSON))
    entries = [
        ("circle", f"stop sequences ({count_label_text(sequences)})"),
        ("triangle-up", f"stop peaks ({count_label_text(peaks)})"),
    ]
    widest = max(math.ceil(_arial_text_width(label, font)) for _, label in entries)
    x0 = size - padding - glyph_gap - widest
    marker_size = int(appearance.get("peak_point_size", 60))
    layers: list[Any] = []
    for index, (shape, label) in enumerate(entries):
        y = padding + font / 2 + index * line
        data = alt.Data(values=[{"label": label}])
        if shape == "circle":
            glyph = alt.Chart(data).mark_point(
                shape="circle",
                filled=True,
                color=crimson,
                opacity=float(appearance.get("grid_point_opacity", 0.3)),
                size=marker_size,
                strokeWidth=0,
            )
        else:
            glyph = alt.Chart(data).mark_point(**peak_triangle_mark(appearance))
        layers.append(glyph.encode(x=alt.value(x0 + 4), y=alt.value(y)))
        layers.append(
            alt.Chart(data)
            .mark_text(align="left", baseline="middle", fontSize=font)
            .encode(x=alt.value(x0 + glyph_gap), y=alt.value(y), text="label:N")
        )
    return layers


def _grid_legend_row(
    appearance: dict[str, Any], *, grid_width: float, count_max: float, threshold_colour: str, star: Any
) -> Any:
    """The one legend line under the grid, left-aligned: the colour bar, the wild-type star and the dashed threshold."""
    font = int(appearance.get("font_size", 15))
    char_width = float(appearance.get("legend_char_width", 0.6))
    marker_gap = float(appearance.get("legend_marker_gap", 10))
    entry_gap = float(appearance.get("legend_item_gap", 28))
    marker_size = float(star.size)
    dash_length = float(appearance.get("legend_dash_length", 24))
    y = font / 2 + 2
    layers: list[Any] = list(
        bar_layers(appearance, x=0.0, y=y, count_max=count_max, font_size=font, tick_font=font)
    )
    x = bar_width(appearance, font) + entry_gap
    star_data = alt.Data(values=[{"label": "Wild type"}])
    layers.append(
        alt.Chart(star_data)
        .mark_point(shape=star.shape, filled=True, color=star.color, size=marker_size, opacity=star.opacity, strokeWidth=0)
        .encode(x=alt.value(x + marker_size**0.5 / 2), y=alt.value(y))
    )
    star_gap = max(marker_gap, marker_size**0.5 + 4)
    layers.append(
        alt.Chart(star_data)
        .mark_text(align="left", baseline="middle", fontSize=font)
        .encode(x=alt.value(x + star_gap), y=alt.value(y), text="label:N")
    )
    x += star_gap + len("Wild type") * font * char_width + entry_gap
    dash_data = alt.Data(values=[{"label": PAPKOU_THRESHOLD}])
    layers.append(
        alt.Chart(dash_data)
        .mark_rule(
            color=threshold_colour,
            strokeDash=[float(v) for v in appearance.get("threshold_dash", [5, 4])],
            strokeWidth=float(appearance.get("threshold_width", 1.2)),
        )
        .encode(x=alt.value(x), x2=alt.value(x + dash_length), y=alt.value(y))
    )
    layers.append(
        alt.Chart(dash_data)
        .mark_text(align="left", baseline="middle", fontSize=font)
        .encode(x=alt.value(x + dash_length + marker_gap), y=alt.value(y), text="label:N")
    )
    height = max(font + 4, math.ceil(bar_height(appearance, font, font)))
    return alt.layer(*layers).properties(width=int(grid_width), height=height)


def build_stop_codon_fitness_grid_figure(
    payload: dict[str, Any], settings: dict[str, Any]
) -> alt.Chart:
    """Supplementary S17: a 3 x 3 grid, rows the stop codon (TGA, TAG, TAA), columns the amino-acid position.

    Every panel is pooled fitness SE (x) against fitness (y, WT = 0) on Figure 6's axes:
    behind, the grey hexagon density of all measured sequences; in front, the sequences
    with exactly that stop codon at that codon position as crimson circles and the peaks
    of the published-threshold tree among them as crimson triangles; the wild-type
    star and the dashed Papkou threshold. Tick labels and axis titles stand on the left
    column and the bottom row only; one legend line under the grid carries the colour bar,
    the wild-type star and the threshold.
    """
    from ._charts import marker_config
    from .peak_uncertainty import _configured_domain, _end_ticks, _row_label_layer, standard_error_ticks

    appearance = _appearance(settings, GRID_ID)
    growth = payload["growth_rates"]
    single = with_peak_flag(single_stop_sequences(growth), payload["peak_sequences"])
    if single.is_empty():
        raise ValueError("No sequence has exactly one stop codon.")
    threshold = _threshold(settings)
    fitness_domain = _configured_domain(appearance, "fitness_domain")
    se_domain = _configured_domain(appearance, "standard_error_domain")
    y_values = sorted(
        {*_end_ticks(fitness_domain, float(appearance.get("fitness_tick_step", 0.1))), threshold}
    )
    se_ticks, se_precision = standard_error_ticks(appearance, se_domain)
    x_title = str(appearance.get("standard_error_title", "Pooled fitness SE"))
    y_title = str(appearance.get("fitness_axis_title", FITNESS_AXIS_TITLE))
    x_scale = alt.Scale(domain=se_domain, nice=False, zero=False)
    y_scale = alt.Scale(domain=fitness_domain, nice=False, zero=False)
    size = int(appearance.get("panel_size", 260))
    gap = int(appearance.get("panel_gap", 20))
    row_gap = int(appearance.get("row_gap", 20))
    first_position = int(appearance.get("first_amino_acid_position", FIRST_AMINO_ACID_POSITION))
    crimson = str(appearance.get("stop_codon_color", STOP_CODON_CRIMSON))
    heading_font = int(appearance.get("heading_font_size", 18))
    star = marker_config(appearance, "wild_type", default_shape="star")
    wild_type = wild_type_row(growth)
    threshold_colour = str(appearance.get("threshold_color", THRESHOLD_GREY))

    # The grey density of every measured sequence: the same in all nine panels.
    everything = (
        growth.select(
            pl.col("se_pooled").cast(pl.Float64).alias("standard_error"),
            pl.col("s").cast(pl.Float64).alias("raw_fitness"),
        )
        .filter(pl.col("standard_error").is_finite() & pl.col("raw_fitness").is_finite())
    )
    bins, radius = density_bins(
        everything,
        x="standard_error",
        y="raw_fitness",
        x_domain=se_domain,
        y_domain=fitness_domain,
        size=size,
        bins_across=int(appearance.get("hexbin_bins", DEFAULT_HEXBIN_BINS)),
    )
    count_max = count_maximum(bins)
    label_expr = (
        f"format(datum.value, abs(datum.value - ({threshold!r})) < 1e-9 ? '.3f' : '.1f')"
    )

    cells: list[Any] = []
    for row_index, codon in enumerate(STOP_CODONS):
        bottom = row_index == len(STOP_CODONS) - 1
        for column, position in enumerate(POSITIONS):
            left = column == 0
            group = single.filter((pl.col("position") == position) & (pl.col("stop_codon") == codon))
            x_axis = alt.Axis(
                title=x_title if bottom else None,
                values=se_ticks,
                format=f".{se_precision}f",
                labels=bottom,
                ticks=True,
                domain=False,
                grid=False,
            )
            y_axis = alt.Axis(
                title=y_title if left else None,
                values=y_values,
                labelExpr=label_expr,
                labels=left,
                ticks=True,
                domain=False,
                grid=False,
            )
            x_enc = alt.X("standard_error:Q", scale=x_scale, axis=x_axis, title=x_title if bottom else None)
            y_enc = alt.Y("raw_fitness:Q", scale=y_scale, axis=y_axis, title=y_title if left else None)
            points = [
                {"standard_error": round(float(se), 6), "raw_fitness": round(float(fit), 5)}
                for se, fit in zip(group["se"].to_list(), group["fitness"].to_list(), strict=True)
            ]
            peak_group = group.filter(pl.col("is_peak"))
            peak_points = [
                {"standard_error": round(float(se), 6), "raw_fitness": round(float(fit), 5)}
                for se, fit in zip(peak_group["se"].to_list(), peak_group["fitness"].to_list(), strict=True)
            ]
            empty = [{"standard_error": None, "raw_fitness": None}]
            layers: list[Any] = [
                density_layer(
                    bins,
                    radius,
                    x_field="standard_error",
                    y_field="raw_fitness",
                    x_scale=x_scale,
                    y_scale=y_scale,
                    x_title=x_title if bottom else None,
                    y_title=y_title if left else None,
                    x_axis=x_axis,
                    y_axis=y_axis,
                    count_max=count_max,
                ),
                alt.Chart(alt.Data(values=[{"raw_fitness": threshold}]))
                .mark_rule(
                    color=threshold_colour,
                    strokeDash=[float(v) for v in appearance.get("threshold_dash", [5, 4])],
                    strokeWidth=float(appearance.get("threshold_width", 1.2)),
                    clip=True,
                )
                .encode(y=y_enc),
                alt.Chart(alt.Data(values=points or empty))
                .mark_circle(
                    size=float(appearance.get("grid_point_size", 14)),
                    color=crimson,
                    opacity=float(appearance.get("grid_point_opacity", 0.3)),
                    clip=True,
                )
                .encode(x=x_enc, y=y_enc),
                alt.Chart(alt.Data(values=peak_points or empty))
                .mark_point(**peak_triangle_mark(appearance), clip=True)
                .encode(x=x_enc, y=y_enc),
            ]
            if wild_type is not None:
                layers.append(
                    alt.Chart(alt.Data(values=[wild_type]))
                    .mark_point(
                        shape=star.shape,
                        color=star.color,
                        size=star.size,
                        filled=True,
                        opacity=star.opacity,
                        clip=True,
                    )
                    .encode(x=x_enc, y=y_enc)
                )
            layers.extend(
                _grid_legend_in_panel(appearance, size=size, sequences=group.height, peaks=peak_group.height)
            )
            if left:
                layers.append(_row_label_layer(f"{codon} ({STOP_CODON_SYMBOLS[codon]})", appearance))
            properties: dict[str, Any] = {"width": size, "height": size}
            if row_index == 0:
                properties["title"] = alt.TitleParams(
                    text=f"AA position {first_position + position - 1}",
                    anchor="middle",
                    fontSize=heading_font,
                    fontWeight="bold",
                    # Vega measures the offset from the drawn content: the left column's y tick
                    # labels stand half a label above the plot, so the other headers sit
                    # ``title_inner_extra`` px further out to line up with it.
                    offset=int(appearance.get("title_offset", 10))
                    + (0 if left else int(appearance.get("title_inner_extra", 13))),
                )
            cells.append(alt.layer(*layers).properties(**properties))
    # One concat of nine cells, three per row, columns aligned across rows (rows keep their own
    # heights, so the rows above the bottom one do not reserve its axis label space): with a row per
    # hconcat the bottom row's x tick labels (the last one overhangs its panel) widened every
    # cell of that row, shifting its middle and right panels right of the panels above.
    # ``gap`` and ``row_gap`` are the horizontal and vertical spacing; the concat takes one number,
    # so the two must be equal.
    if gap != row_gap:
        raise ValueError("stop_codon_fitness_grid: panel_gap and row_gap must be equal.")
    grid = alt.concat(*cells, columns=len(POSITIONS), spacing=gap).resolve_scale(x="shared", y="shared")
    grid.align = {"row": "each", "column": "all"}
    grid_width = len(POSITIONS) * size + (len(POSITIONS) - 1) * gap
    legend = _grid_legend_row(
        appearance, grid_width=grid_width, count_max=count_max, threshold_colour=threshold_colour, star=star
    )
    chart = alt.vconcat(grid, legend, spacing=int(appearance.get("legend_row_gap_below", 12)))
    from .papkou_agreement import apply_density_style

    return apply_density_style(chart, appearance)
