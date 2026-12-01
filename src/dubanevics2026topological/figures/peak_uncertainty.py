"""Fitness against pooled standard error for the four graphs of the peak analysis, 2×2.

Columns are the graph, rows the selection: Papkou graph left of Topographer graph,
nominal (point estimate, no FDR) on top and FDR-corrected (Benjamini-Yekutieli, q from
the saved product, 0.05) below. Each panel is the selected graph of
its own analysis variant (``point_papkou_original``, ``fdr_by_q0.05_papkou_original``,
``point_median_reflected``, ``fdr_by_q0.05_median_reflected``; the variants of
``bootstrap_four_graphs``), read from that variant's saved ``pooled_scatter`` and
``peak_panel_summary`` products. The scatter table gives every measured sequence and the
wild type with their ``is_peak`` flag; the panel's threshold, peak count, SEQUENCE counts
(functional, uncertain where the variant has the class, non-functional) and largest
component size are the product's diagnostics, computed in the product stage and printed
as given (never recomputed here, never read from the manuscript quantity registry).

Every panel: y = fitness relative to WT (ticks: the domain's two ends, 0 and the panel's
own threshold), x = pooled standard error, the threshold as a dashed unlabelled rule.
The wild type is the repository's red star, drawn last on top; peaks are triangles: black,
teal where synonymous (the peak's amino-acid sequence equals its adjacent saddle's in that
panel's own tree, the persistence diagrams' definition). A peak carrying at
least one stop codon gets the diagrams' crimson cross drawn over its own marker (black
or teal triangle), so the overlap with synonymous stays visible. Draw order: black
triangles, teal triangles, crosses. The key's ``●`` for synonymous is a deliberate match
to the persistence diagrams' key; the plotted mark stays a triangle. The synonymous flag is the ``is_synonymous``
column of a panel's scatter table (the leaves table's flag, joined on the peak's DNA sequence);
without that column the figure marks and counts stop codons only.
All sequences are drawn as a grey hexagon density behind the peaks (``figures/_hexbin.py``
on the panel's pixel box over the fixed domains, ``hexbin_bins`` across; a logarithmic count
scale from one sequence, light grey, to the busiest hexagon of any panel, dark grey), so the
inline rows are the hexagons plus the vector marks. Y axis titles only on the left column,
x axis titles only on the bottom row; each column is titled with its graph and each panel with its selection. Every
panel carries a key in its top-right corner in the persistence diagrams' key style
(``peaks (n)``, ``synonymous (n)``, ``≥1 stop (n)``); one legend row under the grid carries
the horizontal colour bar ``Sequences`` (ticks 1, 10, 100, and 1000 only where reached) and
the Wild type star. Scales are shared across all four panels.

Two renders, chosen by ``build_peak_uncertainty_figure(headings=...)``. The titled twin
(``headings=True``) prints each panel's heading and its full text block. The main render
(``headings=False``) has the column headers (``Papkou graph``, ``Topographer graph``)
above the top row only, centred over each column's plot area, a row label (``No FDR``,
``FDR (BY, q = 0.05)``) left of each row, and the panel letters A to D in reading order,
each in line with its panel's fitness axis title. The count lines under the headers are
a switch, ``main_render_panel_counts`` in the figure's table (off as shipped); with them
off the rows stand ``main_row_gap`` pixels apart.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
from typing import Any

import altair as alt
import numpy as np
import polars as pl

from ._charts import (
    _arial_text_width,
    _legend_entry_layers,
    _with_count,
    functional_threshold_layers,
    marker_config,
    tree_marker_size,
)
from ._count_labels import count_label_text, fixed_label_text, general_label_text
from ._density_background import (
    DEFAULT_HEXBIN_BINS,
    bar_height,
    bar_layers,
    bar_width,
    count_maximum,
    density_bins,
    density_layer,
)
from ._panel_letters import panel_letter_layer, panel_letters, pin_y_axis_title
from ..labels import PAPKOU, TOPOGRAPHER, fdr_row_label, graph_label, state_label
from .palette import (
    EMPHASIS_BLACK,
    MEDIAN_GREY,
    STOP_CODON_CRIMSON,
    SYNONYMOUS_TEAL,
)

logger = logging.getLogger(__name__)

FIGURE_ID = "peak_uncertainty"
# The same four variants as ``bootstrap_four_graphs.PANEL_ORDER``; ``build/peak_panels.py``
# declares what each one selects and a test keeps the two lists equal. Display order is
# separate: columns are the graph, rows nominal then FDR-corrected.
PANEL_VARIANTS = (
    "threshold=published_fdr=none",
    "threshold=reflected_fdr=none",
    "threshold=published_fdr=by_q=0.05",
    "threshold=reflected_fdr=by_q=0.05",
)
# The stop symbols of a translated amino-acid sequence. A figure may not import
# product code from ``analysis``; a test keeps this equal to the annotations' own set.
STOP_SYMBOLS = ("*", "%", "^", "&")
# Columns are the graph (Papkou | Topographer), rows the selection (no FDR above BY FDR).
PANEL_GRID = (
    ("threshold=published_fdr=none", "threshold=reflected_fdr=none"),
    ("threshold=published_fdr=by_q=0.05", "threshold=reflected_fdr=by_q=0.05"),
)
# The scatter table of the panel's own graph inside the variant's pooled_scatter product.
SCATTER_TABLE = "candidate_clamped_scatter"


def panel_state(variant: str) -> str:
    """The graph state of a panel variant, for its strict display label."""
    base = "published" if "threshold=published" in variant else "reflected"
    return f"{base}_by" if "fdr=by" in variant else base


def threshold_name(variant: str) -> str:
    """``Papkou`` for a Papkou-cutoff variant, ``Topographer`` for the median-reflected one."""
    if variant not in PANEL_VARIANTS:
        raise ValueError(f"Unknown peak uncertainty panel variant {variant!r}.")
    return PAPKOU if "threshold=published" in variant else TOPOGRAPHER


def row_label(diagnostics: dict[str, Any]) -> str:
    """``Nominal`` for a point estimate, else the method and q of the FDR selection."""
    method = diagnostics.get("fdr_method")
    if method is None:
        return "Nominal"
    return f"{str(method).upper()} q = {general_label_text(diagnostics['fdr_q'])}"


def main_row_label(diagnostics: dict[str, Any]) -> str:
    """The main render's row label: ``No FDR`` or ``FDR (BY, q = 0.05)``, from the diagnostics."""
    return fdr_row_label(diagnostics.get("fdr_method"), diagnostics.get("fdr_q"))


def column_header(variant: str) -> str:
    """The main render's column header: ``Papkou graph`` or ``Topographer graph``."""
    return graph_label("published" if "threshold=published" in variant else "reflected")


def _panel_subtitle(diagnostics: dict[str, Any], *, threshold_line: bool = True) -> list[str]:
    """Subtitle lines of one panel, every number from the product's diagnostics.

    The peak count, the functional threshold (the titled twin only; ``threshold_line``),
    then the sequence counts (SEQUENCES, not peaks; the Uncertain class only where the
    variant has it) and the largest component. The counts are printed through
    ``count_label_text``.
    """
    lines = [f"{count_label_text(diagnostics['peak_count'])} peaks"]
    if threshold_line:
        lines.append(
            "Papkou et al. (2023) · Functional threshold = "
            f"{fixed_label_text(diagnostics['threshold'], 3)}"
        )
    lines.append(
        f"{count_label_text(diagnostics['functional_sequence_count'])} functional sequences"
    )
    uncertain = diagnostics.get("uncertain_sequence_count")
    if uncertain is not None:
        lines.append(f"{count_label_text(uncertain)} uncertain sequences")
    lines.append(
        f"{count_label_text(diagnostics['nonfunctional_sequence_count'])} non-functional sequences"
    )
    lines.append(
        "Largest component: "
        f"{count_label_text(diagnostics['largest_component_vertex_count'])} sequences"
    )
    return lines


def build_peak_uncertainty_figure(
    result: dict[str, Any], settings: dict[str, Any], *, headings: bool = True
) -> Any:
    """Build the 2×2 figure (graphs as columns, FDR settings as rows) from ``result["panels"]``, one payload per analysis variant.

    ``result["panels"]`` maps each of ``PANEL_VARIANTS`` to a payload with a
    ``scatter`` DataFrame and a ``diagnostics`` dict (the variant's saved products). A missing variant is an
    error: no panel stands in for another. Columns are the Papkou and Topographer graphs
    (``PANEL_GRID``); rows are nominal and FDR-corrected. Shared scales, Y axis only
    on the left column, one legend in the top-right panel, a dashed unlabelled rule per panel.

    ``headings=True`` is the titled twin (panel headings and the threshold line, no
    letters); ``headings=False`` is the main render (see the module docstring).
    """
    figure_settings = settings["figures"]["figures"][FIGURE_ID]
    rendering = settings["figures"].get("rendering", {})
    appearance = {**rendering, **figure_settings}

    panels = result.get("panels") or {}
    missing = [variant for variant in PANEL_VARIANTS if variant not in panels]
    if missing:
        raise ValueError(f"Peak uncertainty payload lacks the variants {missing}.")

    # Shared ranges are figure settings, the same on every panel.
    fitness_domain = _configured_domain(appearance, "fitness_domain")
    se_domain = _configured_domain(appearance, "standard_error_domain")
    # Three fitness ticks on every panel: the domain's two ends and 0.
    fitness_ticks = _end_ticks(
        fitness_domain, float(appearance.get("fitness_tick_step", 0.1))
    )

    gap = int(appearance.get("panel_gap", 30))
    row_gap = int(appearance.get("row_gap", gap))
    # The main render's count lines under the column headers are a switch; without
    # them the rows close up to ``main_row_gap``.
    show_counts = headings or bool(appearance.get("main_render_panel_counts", False))
    if not show_counts:
        row_gap = int(appearance.get("main_row_gap", row_gap))
    datasets: dict[str, Any] = {}
    # The grey density of every panel, counted first so that one colour scale (and one
    # bar) spans the busiest hexagon of all four.
    panel_size = int(appearance.get("panel_size", 300))
    densities = {
        variant: density_bins(
            _frame(panels[variant], "scatter"),
            x="standard_error",
            y="raw_fitness",
            x_domain=se_domain,
            y_domain=fitness_domain,
            size=panel_size,
            bins_across=int(appearance.get("hexbin_bins", DEFAULT_HEXBIN_BINS)),
        )
        for row_variants in PANEL_GRID
        for variant in row_variants
    }
    count_max = max(count_maximum(bins) for bins, _ in densities.values())
    rows = len(PANEL_GRID)
    row_labels: list[str] = []
    columns_graph: list[set[str]] = [set() for _ in PANEL_GRID[0]]
    cells: list[list[Any]] = []
    letters = iter(panel_letters(sum(len(row) for row in PANEL_GRID)))

    for row_idx, row_variants in enumerate(PANEL_GRID):
        row_diagnostics = [panels[variant]["diagnostics"] for variant in row_variants]
        labels = [row_label(diagnostics) for diagnostics in row_diagnostics]
        titles = [state_label(panel_state(variant)) for variant in row_variants]
        if len(set(labels)) != 1:
            raise ValueError(f"Panels of one row disagree on the selection: {labels}.")
        row_labels.append(labels[0])
        nominal = row_diagnostics[0].get("fdr_method") is None
        if (row_idx == 0) != nominal:
            raise ValueError(
                "The top row must be nominal (no FDR) and the bottom row FDR-corrected, "
                f"found {labels[0]!r} in row {row_idx}."
            )
        subtitles = [
            _panel_subtitle(diagnostics, threshold_line=headings)
            if show_counts
            else []
            for diagnostics in row_diagnostics
        ]
        # The panels of a row get the same number of lines, so their plots stay level.
        longest = max(len(lines) for lines in subtitles)
        for lines in subtitles:
            lines.extend(["\u00a0"] * (longest - len(lines)))
        row_cells = []
        for col_idx, variant in enumerate(row_variants):
            diagnostics = row_diagnostics[col_idx]
            columns_graph[col_idx].add(threshold_name(variant))
            scatter = _frame(panels[variant], "scatter")
            if "is_synonymous" not in scatter.columns:
                logger.info(
                    "%s: the scatter table has no is_synonymous column; synonymous "
                    "peaks are neither coloured nor counted.",
                    threshold_name(variant),
                )
            wild_type = diagnostics.get("wild_type_sequence")
            _warn_outside_domain(
                scatter,
                fitness_domain=fitness_domain,
                se_domain=se_domain,
                where=f"{threshold_name(variant)} graph / {labels[col_idx]}",
            )
            data_name = f"{variant}_measurements"
            # Inline rows are the vector marks only (peaks and the wild type).
            # The non-peak cloud is the image layer, not another copy of the table.
            datasets[data_name] = _vector_rows(scatter, wild_type).to_dicts()
            row_cells.append(
                _scatter_panel(
                    scatter,
                    data_name=data_name,
                    threshold=float(diagnostics["threshold"]),
                    wild_type=wild_type,
                    fitness_domain=fitness_domain,
                    fitness_ticks=fitness_ticks,
                    se_domain=se_domain,
                    appearance=appearance,
                    density=densities[variant],
                    count_max=count_max,
                    label=titles[col_idx] if headings else column_header(variant),
                    subtitle=subtitles[col_idx],
                    heading_font_size=int(appearance.get("heading_font_size", 18)),
                    subtitle_font_size=int(appearance.get("subtitle_font_size", 14)),
                    show_column_title=headings or row_idx == 0,
                    centre_title=not headings,
                    letter=None if headings else next(letters),
                    row_label=(
                        main_row_label(diagnostics)
                        if not headings and col_idx == 0
                        else None
                    ),
                    show_x_labels=(row_idx == rows - 1),
                    show_y_labels=(col_idx == 0),
                    peak_count=int(diagnostics["peak_count"]),
                )
            )
        cells.append(row_cells)

    column_charts = []
    for col_idx, graphs in enumerate(columns_graph):
        if len(graphs) != 1:
            raise ValueError(f"Panels of one column are not the same graph: {sorted(graphs)}.")
        (_graph,) = graphs  # one graph per column
        column_chart = alt.vconcat(
            *[row_cells[col_idx] for row_cells in cells], spacing=row_gap
        ).resolve_scale(x="shared", y="shared")
        column_charts.append(column_chart)

    # Each panel draws its own y axis (the right column's carries its threshold tick).
    chart = (
        alt.hconcat(*column_charts, spacing=gap)
        .resolve_axis(y="independent")
        .resolve_scale(x="shared", y="shared")
    )
    # One legend row, centred under the whole grid: it takes no panel width.
    grid_width = len(PANEL_GRID[0]) * int(appearance.get("panel_size", 300)) + (
        len(PANEL_GRID[0]) - 1
    ) * gap
    # The right column keeps its own y axis (threshold tick, labels) between the plots.
    grid_width += float(appearance.get("legend_axis_strip", 84)) * (len(PANEL_GRID[0]) - 1)
    legend_row = _legend_row(appearance, grid_width=grid_width, count_max=count_max)
    chart = alt.vconcat(
        chart, legend_row, spacing=int(appearance.get("legend_row_gap_below", 12))
    )
    chart.datasets = datasets
    chart = (
        chart.configure(font=appearance.get("font_family", "Arial, Liberation Sans, Helvetica, sans-serif"))
        .configure_axis(
            labelFontSize=int(appearance.get("font_size", 15)),
            titleFontSize=int(appearance.get("font_size", 15)),
            labelPadding=int(appearance.get("axis_label_padding", 4)),
            titlePadding=int(appearance.get("axis_title_padding", 8)),
            grid=bool(appearance.get("grid", False)),
            domain=False,
            ticks=True,
        )
        .configure_title(fontSize=int(appearance.get("font_size", 15)), anchor="start")
        .configure_view(strokeWidth=0)
    )
    return chart if headings else pin_y_axis_title(chart, appearance)


def _end_ticks(domain: list[float], step: float) -> list[float]:
    """The domain's two ends, rounded outward to ``step``, and 0."""
    precision = max(0, math.ceil(-math.log10(step)))
    lower = round(math.floor(domain[0] / step + 1e-9) * step, precision)
    upper = round(math.ceil(domain[1] / step - 1e-9) * step, precision)
    return sorted({lower, 0.0, upper})


def standard_error_ticks(
    appearance: dict[str, Any], se_domain: list[float]
) -> tuple[list[float], int]:
    """The pooled-SE tick values inside ``se_domain`` (multiples of the tick step) and their decimals."""
    se_step = float(
        appearance.get(
            "standard_error_tick_step", appearance.get("se_tick_step", 0.04)
        )
    )
    se_precision = max(0, math.ceil(-math.log10(se_step)))
    se_min = round(math.floor(se_domain[0] / se_step) * se_step, se_precision)
    se_max = round(math.ceil(se_domain[1] / se_step) * se_step, se_precision)
    ticks = [
        float(round(t, se_precision))
        for t in np.arange(se_min, se_max + se_step / 2, se_step)
        if se_domain[0] <= t <= se_domain[1]
    ]
    return ticks, se_precision


def _frame(panel: dict[str, Any], name: str) -> pl.DataFrame:
    try:
        frame = panel[name]
    except KeyError as error:
        raise KeyError(f"Peak uncertainty panel is missing {name!r}.") from error
    if not isinstance(frame, pl.DataFrame):
        frame = pl.DataFrame(frame)
    return frame


def _outside_domain_counts(
    frame: pl.DataFrame,
    *,
    fitness_domain: list[float],
    se_domain: list[float],
) -> tuple[int, int]:
    """How many rows fall outside the configured fitness and SE ranges.

    A point on the boundary is inside. The raster clamps anything past the
    range onto the frame, so these counts are the stripes that clamp would draw.
    """
    fitness = frame["raw_fitness"]
    error = frame["standard_error"]
    outside_fitness = int(
        ((fitness < fitness_domain[0]) | (fitness > fitness_domain[1])).sum()
    )
    outside_se = int(((error < se_domain[0]) | (error > se_domain[1])).sum())
    return outside_fitness, outside_se


def _warn_outside_domain(
    frame: pl.DataFrame,
    *,
    fitness_domain: list[float],
    se_domain: list[float],
    where: str,
) -> tuple[int, int]:
    outside_fitness, outside_se = _outside_domain_counts(
        frame, fitness_domain=fitness_domain, se_domain=se_domain
    )
    if outside_fitness or outside_se:
        logger.warning(
            "%s: %d %s outside the configured fitness domain %s, "
            "%d %s outside the configured SE domain %s",
            where,
            outside_fitness,
            "point" if outside_fitness == 1 else "points",
            fitness_domain,
            outside_se,
            "point" if outside_se == 1 else "points",
            se_domain,
        )
    return outside_fitness, outside_se


def _configured_domain(appearance: dict[str, Any], key: str) -> list[float]:
    """A two-number axis range from the figure table."""
    domain = appearance.get(key)
    if not isinstance(domain, (list, tuple)) or len(domain) != 2:
        raise ValueError(f"Figure settings must include {key} as [minimum, maximum].")
    lower, upper = float(domain[0]), float(domain[1])
    if upper <= lower:
        raise ValueError(f"{key} must run from a lower value to a higher one.")
    return [lower, upper]


def _ticks(domain: list[float], step: float) -> list[float]:
    """Tick positions on ``domain`` at multiples of ``step``."""
    if step <= 0:
        raise ValueError("Tick step must be positive.")
    precision = max(0, math.ceil(-math.log10(step)))
    start = math.ceil(domain[0] / step - 1e-9) * step
    stop = math.floor(domain[1] / step + 1e-9) * step
    ticks: list[float] = []
    value = start
    while value <= stop + step * 1e-6:
        ticks.append(round(value, precision))
        value += step
    return ticks


def _scatter_panel(
    frame: pl.DataFrame,
    *,
    data_name: str,
    threshold: float,
    wild_type: str | None = None,
    fitness_domain: list[float],
    fitness_ticks: list[float],
    se_domain: list[float],
    appearance: dict[str, Any],
    density: tuple[pl.DataFrame, float],
    count_max: float,
    label: str,
    heading_font_size: int,
    subtitle_font_size: int,
    show_column_title: bool,
    show_x_labels: bool,
    show_y_labels: bool,
    peak_count: int | None = None,
    subtitle: list[str],
    letter: str | None = None,
    row_label: str | None = None,
    centre_title: bool = False,
) -> Any:
    required = {
        "dna_sequence",
        "aa_sequence",
        "raw_fitness",
        "standard_error",
        "is_peak",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Scatter table is missing columns: {sorted(missing)}.")
    data = alt.NamedData(name=data_name)
    x_title = appearance.get("standard_error_title", "Pooled fitness SE")
    y_title = appearance.get("fitness_axis_title", "Fitness (WT = 0)")
    # One switch, ``grid`` in the figure's table (false: ticks only, no grid lines),
    # for the chart-wide default and for every axis.
    grid = bool(appearance.get("grid", False))
    se_ticks, se_precision = standard_error_ticks(appearance, se_domain)
    x_axis = alt.Axis(
        title=x_title if show_x_labels else None,
        values=se_ticks,
        format=f".{se_precision}f",
        labels=show_x_labels,
        ticks=True,
        domain=False,
        grid=grid,
    )
    # Three fitness ticks (the domain's two ends and 0, one decimal) and this panel's
    # threshold as a three-decimal tick. The right column keeps only its threshold
    # tick, so each panel names the one threshold it uses.
    threshold_tick = float(threshold)
    y_values = sorted({*fitness_ticks, threshold_tick}) if show_y_labels else [threshold_tick]
    y_axis = alt.Axis(
        title=y_title if show_y_labels else None,
        values=y_values,
        labels=True,
        labelExpr=(
            f"format(datum.value, abs(datum.value - ({threshold_tick!r})) < 1e-9 "
            "? '.3f' : '.1f')"
        ),
        ticks=True,
        domain=False,
        grid=grid,
    )
    x_scale = alt.Scale(domain=se_domain, nice=False, zero=False)
    y_scale = alt.Scale(domain=fitness_domain, nice=False, zero=False)
    common = {
        "x": alt.X("standard_error:Q", title=x_title, axis=x_axis, scale=x_scale),
        "y": alt.Y("raw_fitness:Q", title=y_title, axis=y_axis, scale=y_scale),
        "tooltip": [
            alt.Tooltip("dna_sequence:N", title="DNA"),
            alt.Tooltip("aa_sequence:N", title="AA"),
            alt.Tooltip("raw_fitness:Q", title=y_title, format=".6f"),
            alt.Tooltip("standard_error:Q", title=x_title, format=".6f"),
            alt.Tooltip("is_peak:N", title="Raw-fitness peak"),
        ],
    }
    # The wild type is drawn once, as the star on top; the triangles leave it out.
    not_wild_type = (
        "true"
        if wild_type is None
        else f"datum.dna_sequence != {json.dumps(wild_type)}"
    )
    panel_size = int(appearance.get("panel_size", 300))
    # The grey density of all sequences: the bottom layer, on the same fields, scales and
    # axes as the vector marks, so the axes stay a single pair.
    bins, radius = density
    non_peaks = density_layer(
        bins,
        radius,
        x_field="standard_error",
        y_field="raw_fitness",
        x_scale=x_scale,
        y_scale=y_scale,
        x_title=x_title,
        y_title=y_title,
        x_axis=x_axis,
        y_axis=y_axis,
        count_max=count_max,
    )
    synonymous_color = str(appearance.get("synonymous_teal", SYNONYMOUS_TEAL))

    peak_size = int(appearance.get("peak_point_size", 112))
    peak_opacity = float(appearance.get("stop_codon_tree_opacity", 0.7))

    def peak_layer(condition: str, color: str, shape: str) -> Any:
        return (
            alt.Chart(data)
            .transform_filter(f"datum.is_peak == true && {not_wild_type}{condition}")
            .mark_point(
                shape=shape,
                filled=True,
                size=peak_size,
                color=color,
                # The persistence diagrams' translucency, so overlapping peaks show through.
                opacity=peak_opacity,
                strokeWidth=0,
            )
            .encode(**common)
        )

    classes = peak_classes(frame)
    # Every peak is a triangle: black, or teal where synonymous. The stop cross goes on
    # top of either, so a peak that is both reads as a teal triangle with a red cross.
    # (The key's ``●`` for synonymous is a deliberate match to the persistence diagrams'
    # key; the plotted mark stays a triangle, as on those diagrams.)
    if classes["synonymous"] is None:
        peaks = peak_layer("", str(appearance.get("peak_color", EMPHASIS_BLACK)), "triangle-up")
    else:
        peaks = peak_layer(
            " && datum.is_synonymous != true",
            str(appearance.get("peak_color", EMPHASIS_BLACK)),
            "triangle-up",
        )
    coloured = []
    if classes["synonymous"] is not None:
        coloured.append(
            peak_layer(" && datum.is_synonymous == true", synonymous_color, "triangle-up")
        )
    coloured.append(_stop_cross_layer(data, common, not_wild_type, appearance))
    (threshold_rule,) = functional_threshold_layers(
        threshold,
        scale=y_scale,
        axis=y_axis,
        color=appearance.get("threshold_color", MEDIAN_GREY),
        dash=[float(value) for value in appearance.get("threshold_dash", [5, 4])],
        width=float(appearance.get("threshold_width", 1.2)),
        # No label is drawn (``label_text=None``), so these two are unused.
        font_size=0,
        label_x=0,
        label_text=None,
    )
    # Peaks sit on the topmost data layer, above the threshold rule.
    layers = [non_peaks, threshold_rule]
    layers.append(peaks)
    layers.extend(coloured)
    if row_label is not None:
        layers.append(_row_label_layer(row_label, appearance))
    if peak_count is not None:
        layers.extend(_peak_key_layers(peak_count, classes, appearance))
    if wild_type is not None and wild_type in set(frame["dna_sequence"].to_list()):
        # The topmost layer of the panel, in the style of the trees' wild-type star.
        star = marker_config(appearance, "wild_type", default_shape="star")
        layers.append(
            alt.Chart(data)
            .transform_filter(f"datum.dna_sequence == {json.dumps(wild_type)}")
            .mark_point(
                shape=star.shape,
                color=star.color,
                size=star.size,
                filled=True,
                opacity=star.opacity,
            )
            .encode(**common)
        )
    if letter is not None:
        layers.append(panel_letter_layer(letter, appearance))
    title_kwargs: dict[str, Any] = {
        "subtitle": subtitle,
        "fontSize": heading_font_size if show_column_title else 1,
        "subtitleFontSize": subtitle_font_size,
        "fontWeight": "bold",
        # The main render centres a column header over the plot area; the twin's
        # panel headings start at its left edge.
        "anchor": "middle" if centre_title else "start",
        "offset": int(appearance.get("title_offset", 10)),
    }
    properties: dict[str, Any] = {
        "width": panel_size,
        "height": int(appearance.get("panel_size", 300)),
    }
    if show_column_title or subtitle:
        properties["title"] = alt.TitleParams(
            # An empty heading would drop the subtitle with it: a no-break space keeps it.
            text=label if show_column_title else "\u00a0",
            **title_kwargs,
        )
    panel = alt.layer(*layers).properties(**properties)
    return panel


def _stop_cross_layer(
    data: Any, common: dict[str, Any], not_wild_type: str, appearance: dict[str, Any]
) -> Any:
    """The stop-codon cross over a peak's own marker, as on the persistence diagrams.

    Figure 5's cross (``stop_cross_layer``: shape, colour, opacity ``stop_codon_tree_opacity``)
    at the diagrams' cross-to-marker proportion: on the diagrams the cross has the marker's own
    area (``stop_codon_tree_size`` both), so here it has the peak triangle's area
    (``peak_point_size``). The stroke width ``stop_codon_stroke_width`` scales by the same
    linear ratio as the size (square root of the area ratio), so the cross keeps its look.
    """
    marker = marker_config(appearance, "stop_codon", default_shape="x")
    diagram_size = tree_marker_size(appearance)
    triangle_size = int(appearance.get("peak_point_size", 112))
    linear = (triangle_size / diagram_size) ** 0.5
    return (
        alt.Chart(data)
        .transform_filter(
            f"datum.is_peak == true && {not_wild_type} && datum.has_stop_codon == true"
        )
        .mark_point(
            shape=marker.shape,
            color=marker.color,
            size=triangle_size,  # cross size = triangle size x 1 (both tree_marker_size on the diagrams)
            opacity=float(appearance.get("stop_codon_tree_opacity", 0.7)),
            # The stop_codon cross is a stroke with no interior.
            filled=False,
            strokeWidth=float(appearance.get("stop_codon_stroke_width", 0.5)) * linear,
        )
        .encode(**common)
    )


def _row_label_layer(text: str, appearance: dict[str, Any]) -> Any:
    """A row label left of the y axis, rotated to read upwards, centred on the panel's height."""
    height = int(appearance.get("panel_size", 300))
    return (
        alt.Chart(alt.Data(values=[{"label": text}]))
        .mark_text(
            angle=270,
            align="center",
            baseline="bottom",
            fontSize=int(appearance.get("heading_font_size", 18)),
            fontWeight="bold",
            clip=False,
        )
        .encode(
            x=alt.value(-float(appearance.get("row_label_offset", 90))),
            y=alt.value(height / 2),
            text="label:N",
        )
    )


def _stop_flag() -> pl.Expr:
    """True where the amino-acid sequence holds a stop symbol (``STOP_SYMBOLS``)."""
    return (
        pl.col("aa_sequence")
        .fill_null("")
        .str.contains_any(list(STOP_SYMBOLS))
        .alias("has_stop_codon")
    )


def _vector_rows(frame: pl.DataFrame, wild_type: str | None) -> pl.DataFrame:
    """Rows drawn as vector marks: peaks, plus the wild type when it is present.

    Each row carries ``has_stop_codon`` (derived from ``aa_sequence``) and, when the
    scatter table has the leaves flag, ``is_synonymous`` (null read as false).
    """
    mask = pl.col("is_peak")
    if wild_type is not None:
        mask = mask | (pl.col("dna_sequence") == wild_type)
    rows = frame.filter(mask).with_columns(_stop_flag())
    if "is_synonymous" in rows.columns:
        rows = rows.with_columns(pl.col("is_synonymous").fill_null(False))
    return rows


def peak_classes(frame: pl.DataFrame) -> dict[str, int | None]:
    """Counts of a panel's peaks by class: ``stop_codon`` (at least one stop symbol in the
    amino-acid sequence) and ``synonymous`` (the leaves table's ``is_synonymous`` flag:
    the peak's amino acids equal its adjacent saddle's in this panel's own tree).

    A peak can be in both. ``synonymous`` is ``None`` when the table has no
    ``is_synonymous`` column, so the figure cannot count or colour that class.
    """
    peaks = frame.filter(pl.col("is_peak")).with_columns(_stop_flag())
    synonymous = None
    if "is_synonymous" in peaks.columns:
        synonymous = int(peaks["is_synonymous"].fill_null(False).sum())
    return {"stop_codon": int(peaks["has_stop_codon"].sum()), "synonymous": synonymous}


def _raster_cloud(
    cloud: pl.DataFrame,
    *,
    se_domain: list[float],
    fitness_domain: list[float],
    size: int,
    color: str,
    opacity: float,
    point_size: float,
) -> str:
    """PNG of the non-peak cloud, one pixel per panel pixel, as a data URL.

    The image covers ``se_domain`` × ``fitness_domain`` exactly (left/bottom to
    right/top). Vega's symbol ``size`` is the bounding-square area, so a circle
    of that size has diameter ``sqrt(size)``. Matplotlib's scatter area is the
    disc, ``π r²``, and at 72 dpi one point is one pixel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dpi = 72
    figure = plt.figure(figsize=(size / dpi, size / dpi), dpi=dpi)
    axes = figure.add_axes((0, 0, 1, 1))
    if cloud.height:
        radius = math.sqrt(point_size) / 2
        axes.scatter(
            cloud["standard_error"].to_numpy(),
            cloud["raw_fitness"].to_numpy(),
            s=math.pi * radius * radius,
            c=color,
            alpha=opacity,
            linewidths=0,
            edgecolors="none",
        )
    axes.set_xlim(se_domain[0], se_domain[1])
    axes.set_ylim(fitness_domain[0], fitness_domain[1])
    axes.axis("off")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, transparent=True, pad_inches=0)
    plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _legend_font_size(appearance: dict[str, Any]) -> int:
    """The legend uses the panel title's font size (``heading_font_size``)."""
    return int(appearance.get("heading_font_size", 18))


def _peak_key_layers(
    peak_count: int, classes: dict[str, int | None], appearance: dict[str, Any]
) -> list[Any]:
    """The panel's key in its top-right corner: ``peaks (n)``, ``synonymous (n)``, ``≥1 stop (n)``.

    The persistence diagrams' key style (``persistence_legend_layers``): the same glyph
    and label layers, font size and line gap (Arial label widths unless ``persistence_legend_text_width`` says
    ``estimate``), labels left-aligned beside their glyph and
    the block right-aligned, but at the top (``legend_padding`` px from the top and right
    edges) one entry per line. The glyphs are the persistence diagrams' key glyphs: ``▲`` black, ``●`` teal (a deliberate match to those keys; the plotted synonymous mark is a teal triangle) and ``×`` crimson (the plotted cross). The
    synonymous entry is left out when the panel has no flag to count. Counts go through
    ``count_label_text``.
    """
    size = int(appearance.get("panel_size", 300))
    padding = float(appearance.get("legend_padding", 8))
    font_size = int(
        appearance.get(
            "persistence_legend_font_size", appearance.get("legend_font_size", 15)
        )
    )
    line = font_size + int(appearance.get("persistence_legend_line_gap", 4))
    glyph = 14
    entries = [
        (
            "\u25b2",
            _with_count("peaks", peak_count),
            str(appearance.get("peak_color", EMPHASIS_BLACK)),
        )
    ]
    if classes["synonymous"] is not None:
        entries.append(
            (
                "\u25cf",
                _with_count("synonymous", classes["synonymous"]),
                str(appearance.get("synonymous_teal", SYNONYMOUS_TEAL)),
            )
        )
    entries.append(
        (
            "\u00d7",
            _with_count("\u22651 stop", classes["stop_codon"]),
            str(appearance.get("stop_codon_color", STOP_CODON_CRIMSON)),
        )
    )
    # Tabulated Arial advances by default, so the block's right edge meets the padding.
    if appearance.get("persistence_legend_text_width", "arial") == "arial":

        def label_width(label: str) -> int:
            return math.ceil(_arial_text_width(label, font_size))

    else:

        def label_width(label: str) -> int:
            return math.ceil(0.55 * font_size * len(label))

    x0 = size - padding - glyph - max(label_width(label) for _, label, _ in entries)
    layers: list[Any] = []
    for index, (glyph_mark, label, color) in enumerate(entries):
        y = padding + font_size / 2 + index * line
        layers.extend(_legend_entry_layers(glyph_mark, label, color, x0, y, font_size))
    return layers


def _legend_row(
    appearance: dict[str, Any],
    *,
    grid_width: float,
    entries: tuple[tuple[str, str, str, float], ...] | None = None,
    font_size: int | None = None,
    count_max: float | None = None,
) -> Any:
    """Legend as one horizontal row centred under the grid: the colour bar, then Wild type.

    ``count_max`` (the busiest hexagon) draws the horizontal ``Sequences`` colour bar
    (``_density_background.bar_layers``) first, when ``entries`` is not given or ``count_max``
    is.

    The peak classes are keyed inside each panel (``_peak_key_layers``).

    Each glyph repeats the plotted mark's own style (colour, opacity, shape, size) and
    stands ``legend_marker_gap`` pixels left of its label; entries are ``legend_item_gap``
    pixels apart. The text is the title's font size and ``legend_char_width`` is the
    average glyph width as a fraction of it. The row's chart starts at the left edge of
    the first plot (Vega-Lite's concat origin, the axes hang left of it), so centring
    on ``grid_width``, the two plots and their gap, centres it under the grid.

    ``entries`` replaces the two default entries: ``(label, shape, colour, opacity)``
    each, where the shape ``"dash"`` is a short dashed line in the threshold rule's style
    (``threshold_dash`` and ``threshold_width``) instead of a point. ``font_size`` replaces
    the title's size (S16 sets its row to the axis tick labels' size).
    """
    if font_size is None:
        font_size = _legend_font_size(appearance)
    char_width = float(appearance.get("legend_char_width", 0.6))
    marker_gap = float(appearance.get("legend_marker_gap", 10))
    entry_gap = float(appearance.get("legend_item_gap", 28))
    marker_size = int(appearance.get("peak_point_size", 112))
    dash_length = float(appearance.get("legend_dash_length", 24))
    star = marker_config(appearance, "wild_type", default_shape="star")
    if entries is None:
        # The wild type repeats its plotted star (the trees' red star).
        entries = (("Wild type", star.shape, star.color, star.opacity),)
    # A dashed sample starts at the entry's x and is ``dash_length`` wide, so its label
    # sits that much further right than a point's.
    extras = [dash_length if shape == "dash" else 0.0 for _, shape, *_ in entries]
    widths = [len(label) * font_size * char_width for label, *_ in entries]
    tick_font = int(appearance.get("font_size", 15))
    block = bar_width(appearance, font_size) if count_max is not None else 0.0
    total = (
        sum(marker_gap + extra + width for width, extra in zip(widths, extras, strict=True))
        + entry_gap * (len(entries) - 1)
        + (block + entry_gap if count_max is not None else 0.0)
    )
    x = (grid_width - total) / 2
    y = font_size / 2 + 2
    layers: list[Any] = []
    if count_max is not None:
        layers.extend(
            bar_layers(
                appearance,
                x=x,
                y=y,
                count_max=count_max,
                font_size=font_size,
                tick_font=tick_font,
            )
        )
        x += block + entry_gap
    for (label, shape, color, opacity), width, extra in zip(
        entries, widths, extras, strict=True
    ):
        data = alt.Data(values=[{"label": label}])
        if shape == "dash":
            layers.append(
                alt.Chart(data)
                .mark_rule(
                    color=color,
                    opacity=opacity,
                    strokeDash=[
                        float(value) for value in appearance.get("threshold_dash", [5, 4])
                    ],
                    strokeWidth=float(appearance.get("threshold_width", 1.2)),
                )
                .encode(
                    x=alt.value(x),
                    x2=alt.value(x + extra),
                    y=alt.value(y),
                )
            )
        else:
            layers.append(
                alt.Chart(data)
                .mark_point(
                    shape=shape,
                    filled=True,
                    color=color,
                    size=marker_size,
                    opacity=opacity,
                    strokeWidth=0,
                )
                .encode(x=alt.value(x), y=alt.value(y))
            )
        layers.append(
            alt.Chart(data)
            .mark_text(align="left", baseline="middle", fontSize=font_size, dx=0)
            .encode(
                x=alt.value(x + marker_gap + extra), y=alt.value(y), text="label:N"
            )
        )
        x += marker_gap + extra + width + entry_gap
    height = font_size + 4
    if count_max is not None:
        height = max(height, int(math.ceil(bar_height(appearance, font_size, tick_font))))
    return alt.layer(*layers).properties(width=int(grid_width), height=height)
