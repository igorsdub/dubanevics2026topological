"""Survival curve of the nominal peak persistences with the bootstrap quantile range.

The bootstrapped persistence threshold is twice the radius, the band quantile of the
real draws' bottleneck distance to the nominal diagram. The step plot is the
survival curve of the nominal peaks: the threshold on x from 0, the number of peaks
with persistence strictly above it on y, read from ``peaks_by_threshold.parquet`` (exact
steps, no bootstrap draws). The range of thresholds the bootstrap can produce,
from the threshold at band quantile 0 to the one at band quantile 1 (``peaks_by_band_quantile.parquet``),
is shaded; a band-quantile axis above the plot spans exactly that interval, with ticks at
the threshold of each configured band quantile (monotone linear interpolation over the
scan's strictly increasing quantile grid, so no tick falls outside the shading), a dashed
rule marks the stage's band quantile with its threshold and count, and the number of
bootstrap draws is printed in the top-right corner when the scan records it. The panel size and every font
size are those of ``linked_tree_persistence`` (the shared
``[rendering]`` settings); the subtitle is a list of phrases, each wrapped on its
own to ``subtitle_wrap`` characters.

Every number the marker label and the subtitle print is the manuscript quantity
registry's display text (``analysis["manuscript_quantities"]``); the figure's own
floats only place the marks. The top-axis band-quantile ticks are scale furniture
and stay exempt.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import polars as pl

from ..analysis.manuscript_quantities import BOOTSTRAP, agree, value_text
from ._count_labels import count_label_text, fixed_label_text, general_label_text
from .candidate_tree_biology import biology_renderings, wrap_phrases
from ..labels import fdr_level_text, settings_fdr_q, state_label
from .palette import BAND_GREY, EMPHASIS_BLACK, TREE_HEIGHT, TREE_WIDTH

FIGURE_ID = "bootstrap_band_quantile_scan"
GRID_FIGURE_ID = "bootstrap_band_quantile_scan_grid"


def top_axis_ticks(scan: pl.DataFrame, quantiles: list[float]) -> pl.DataFrame:
    """Return each requested band quantile and its bootstrapped threshold (twice the radius)."""
    q = scan["q"].to_numpy()
    c = scan["c"].to_numpy()
    if not np.all(np.diff(q) > 0):
        raise ValueError("The scan's q grid must be strictly increasing.")
    if np.any(np.diff(c) < 0):
        raise ValueError("The scan's c must be non-decreasing in q.")
    wanted = np.asarray(quantiles, dtype=float)
    if wanted.size and (wanted.min() < q[0] or wanted.max() > q[-1]):
        raise ValueError("Top-axis quantiles must lie within the scanned range.")
    return pl.DataFrame(
        {
            "q": wanted,
            "tau": 2.0 * np.interp(wanted, q, c),
            "label": [f"{value:g}" for value in wanted],
        }
    )


def top_axis_quantiles(rendering: dict[str, Any], band_quantile: float) -> list[float]:
    """Return the band quantiles of the top axis, ascending and without repeats.

    ``top_axis_quantiles`` in ``config/figures.toml`` lists numbers and the word
    ``"band_quantile"``, which stands for the run's configured band quantile.
    """
    wanted = rendering.get("top_axis_quantiles", [0.0, 0.5, "band_quantile", 1.0])
    values = {
        float(band_quantile) if item == "band_quantile" else float(item)
        for item in wanted
    }
    return sorted(values)


def top_axis_label_rows(
    positions: list[float], labels: list[str], font_size: float
) -> list[int]:
    """Assign each tick label (ascending positions, in pixels) to the lowest row it fits.

    A label goes in the first row where it clears, by a few pixels, every label already in
    that row; the width of a label is estimated from the font size.
    """
    # Arial digits are 0.556 em wide and the point 0.278 em; a label is clear when its
    # box and its neighbour's are at least three pixels apart.
    half = [
        font_size * sum(0.278 if char == "." else 0.556 for char in label) / 2.0 + 1.5
        for label in labels
    ]
    rows: list[int] = []
    for index, position in enumerate(positions):
        row = 0
        while any(
            rows[other] == row
            and abs(position - positions[other]) < half[index] + half[other]
            for other in range(index)
        ):
            row += 1
        rows.append(row)
    return rows


def top_axis_layers(
    run: dict[str, Any],
    rendering: dict[str, Any],
    x_axis: Any,
    scan: pl.DataFrame,
    *,
    x_max: float,
    width: float,
    reserved_rows: int = 0,
) -> tuple[list[Any], float]:
    """Return the layers and pixel height of the band-quantile axis above the plot.

    One rule spans the shaded interval ``[tau_low, tau_high]`` in a strip above the plot
    area; ticks stand on it and their labels above them, at the band quantiles of
    ``top_axis_quantiles`` (the configured band quantile included), each placed at the
    threshold twice its radius, so the first and last ticks are the interval's edges and
    the band quantile's tick sits on the dashed marker. Neighbouring labels that would
    overlap go to a higher row; the axis title stands above the highest row
    (``reserved_rows`` keeps the titles of several panels at one height). The marks are
    outside the plot area and unclipped, so the chart grows by the strip's height and the
    figure or panel title stands above it. Every size is in pixels; the second value is
    the strip's height.
    """
    font_size = float(rendering.get("font_size", 15))
    ink = str(rendering.get("rule_color", EMPHASIS_BLACK))
    gap = float(rendering.get("top_axis_gap", 6.0))
    tick = float(rendering.get("top_tick_length", 5.0))
    ticks = top_axis_ticks(scan, top_axis_quantiles(rendering, run["quantile"]))
    rows = top_axis_label_rows(
        [float(t) / x_max * width for t in ticks["tau"].to_list()],
        ticks["label"].to_list(),
        font_size,
    )
    row_height = font_size + 2.0
    ticks = ticks.with_columns(
        pl.Series(
            "label_y",
            [-(gap + tick + 2.0 + row * row_height) for row in rows],
            dtype=pl.Float64,
        )
    )
    n_rows = max(max(rows) + 1, reserved_rows)
    title_y = -(gap + tick + 2.0 + n_rows * row_height + 2.0)
    axis_row = pl.DataFrame({"tau": [run["tau_low"]], "tau_end": [run["tau_high"]]})
    axis_line = (
        alt.Chart(axis_row)
        .mark_rule(
            clip=False,
            color=ink,
            strokeWidth=float(rendering.get("top_tick_width", 1.0)),
        )
        .encode(x=x_axis, x2="tau_end:Q", y=alt.value(-gap))
    )
    tick_marks = (
        alt.Chart(ticks)
        .mark_tick(
            clip=False,
            orient="vertical",
            color=ink,
            thickness=float(rendering.get("top_tick_width", 1.0)),
            size=tick,
        )
        .encode(x=x_axis, y=alt.value(-(gap + tick / 2.0)))
    )
    tick_labels = (
        alt.Chart(ticks)
        .mark_text(baseline="bottom", clip=False, color=ink, fontSize=font_size)
        .encode(x=x_axis, y=alt.Y("label_y:Q", scale=None), text="label:N")
    )
    axis_title = (
        alt.Chart(
            pl.DataFrame(
                {
                    "tau": [(run["tau_low"] + run["tau_high"]) / 2.0],
                    "title": [str(rendering.get("top_axis_title", "Band quantile"))],
                }
            )
        )
        .mark_text(baseline="bottom", clip=False, color=ink, fontSize=font_size)
        .encode(x=x_axis, y=alt.value(title_y), text="title:N")
    )
    height = -title_y + font_size + 2.0
    return [axis_line, tick_marks, tick_labels, axis_title], height


def draws_note_text(rendering: dict[str, Any], draws: int | str | None) -> str | None:
    """Return the draw-count note (``draws_note_template``) or ``None`` without a draw count."""
    if not draws or draws == "0":
        return None
    template = str(rendering.get("draws_note_template", "{draws} bootstrap draws"))
    return template.format(draws=draws)


def draws_note_layer(text: str, rendering: dict[str, Any], *, width: float) -> Any:
    """Return the text layer of the draw count in the top-right corner inside the plot."""
    size = float(rendering.get("draws_note_font_size", rendering.get("font_size", 15)))
    return (
        alt.Chart(pl.DataFrame({"note": [text]}))
        .mark_text(
            align="right",
            baseline="top",
            clip=False,
            dx=-4,
            dy=4,
            color=str(rendering.get("rule_color", EMPHASIS_BLACK)),
            fontSize=size,
        )
        .encode(x=alt.value(width), y=alt.value(0), text="note:N")
    )


def scan_run(
    scan: pl.DataFrame,
    survival: pl.DataFrame | None,
    summary_settings: dict[str, Any],
    total: int,
    label: str | None = None,
) -> dict[str, Any]:
    """Collect one bootstrap run's tables and numbers for drawing (never printed).

    ``survival`` is only drawn by the single-run figure; the seed overlay passes
    ``None``.
    """
    quantile = float(summary_settings["band_quantile"])
    row = scan.filter(pl.col("q") == quantile)
    if row.height != 1:
        raise ValueError(f"The scan has no grid point at q = {quantile}.")
    return {
        "scan": scan,
        "survival": survival,
        "label": label,
        "quantile": quantile,
        "tau_star": 2.0 * float(row["c"][0]),
        "count_star": int(row["surviving_peaks"][0]),
        "draws": int(summary_settings.get("n_replicates") or 0),
        "seed": int(summary_settings["seed"]),
        "total": int(total),
        "tau_low": 2.0 * float(scan["c"].min()),
        "tau_high": 2.0 * float(scan["c"].max()),
    }


def check_run_against_registry(
    run: dict[str, Any], quantities: Any, *, range_keys: bool = False
) -> None:
    """Raise unless each scan-derived value equals the registry value that is printed.

    The marker position and the shaded range come from ``peaks_by_band_quantile.parquet`` while the
    printed text comes from the registry; nothing else ties them together. Compared
    exactly (the registry's ``agree`` rule) against the registry's exact ``value``
    text, not its rounded display. ``range_keys`` adds the minimum and maximum
    bootstrapped persistence threshold, for a figure that prints them.
    """
    pairs = [
        ("bootstrap.persistence_threshold.value", run["tau_star"]),
        ("bootstrap.candidate.after_band_rule.peak_count", run["count_star"]),
    ]
    if range_keys:
        prefix = "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_"
        pairs += [(prefix + "min", run["tau_low"]), (prefix + "max", run["tau_high"])]
    for key, drawn in pairs:
        agree(
            (f"registry {key}", quantities.value(key)),
            (f"peaks_by_band_quantile.parquet value drawn for {key}", value_text(drawn)),
            BOOTSTRAP,
        )


def x_domain_max(
    run: dict[str, Any], rendering: dict[str, Any], shared_x_max: float | None = None
) -> float:
    """Return the upper end of the x domain: the shared maximum, else the run's own reach."""
    if shared_x_max is not None:
        return float(shared_x_max)
    return max(
        min(
            float(run["survival"]["tau"].max()),
            float(rendering.get("tau_axis_max", 1.5)),
        ),
        run["tau_high"],
    )


def scan_axes(
    run: dict[str, Any],
    rendering: dict[str, Any],
    *,
    shared_x_max: float | None = None,
    show_titles: bool = True,
    show_x_labels: bool = True,
    grid: bool = False,
) -> tuple[Any, Any]:
    """Return the x and y axes of the run's survival plot.

    ``shared_x_max`` fixes the x domain to ``[0, shared_x_max]`` (a scale shared by
    several panels); otherwise it reaches the run's own ``tau_high``. ``show_titles``
    False leaves both axis titles to the caller (one shared title for a grid), and
    ``show_x_labels`` False drops the x tick labels. ``grid`` turns gridlines on.
    """
    tau_max = x_domain_max(run, rendering, shared_x_max)
    x_title = (
        str(rendering.get("x_axis_title", "Persistence threshold"))
        if show_titles
        else None
    )
    y_title = (
        str(rendering.get("y_axis_title", "Peaks with persistence > threshold"))
        if show_titles
        else None
    )
    x_axis = alt.X(
        "tau:Q",
        title=x_title,
        scale=alt.Scale(domain=[0, tau_max], nice=False, zero=True),
        axis=alt.Axis(grid=grid, domain=False, labels=show_x_labels, title=x_title),
    )
    y_axis = alt.Y(
        "surviving_peaks:Q",
        title=y_title,
        scale=alt.Scale(domain=[0, run["total"]], nice=False),
        axis=alt.Axis(grid=grid, domain=False, title=y_title),
    )
    return x_axis, y_axis


def scan_run_layers(
    run: dict[str, Any],
    rendering: dict[str, Any],
    x_axis: Any,
    y_axis: Any,
    marker_text: str,
) -> list[Any]:
    """Return the shading, step line, rule and note of the run.

    The rule and the note stand at the point where the quantile meets the curve;
    no point mark is drawn there. ``marker_text`` is the note's text.
    """
    ink = str(rendering.get("rule_color", EMPHASIS_BLACK))
    line = (
        alt.Chart(run["survival"])
        .mark_line(
            clip=True,
            interpolate="step-after",
            strokeWidth=float(rendering.get("line_width", 1.4)),
            color=str(rendering.get("line_color", EMPHASIS_BLACK)),
        )
        .encode(x=x_axis, y=y_axis, tooltip=["tau:Q", "surviving_peaks:Q"])
    )
    shade_table = pl.DataFrame({"tau": [run["tau_low"]], "tau_end": [run["tau_high"]]})
    shade = (
        alt.Chart(shade_table)
        .mark_rect(
            clip=True,
            opacity=float(rendering.get("shade_opacity", 0.25)),
            color=str(rendering.get("shade_color", BAND_GREY)),
        )
        .encode(x=x_axis, x2="tau_end:Q")
    )
    marker = pl.DataFrame(
        {
            "tau": [run["tau_star"]],
            "surviving_peaks": [run["count_star"]],
            "label": [marker_text],
        }
    )
    rule = (
        alt.Chart(marker)
        .mark_rule(
            strokeDash=list(rendering.get("rule_dash", [4, 3])),
            strokeWidth=float(rendering.get("rule_width", 1.0)),
            color=ink,
        )
        .encode(x=x_axis)
    )
    note = (
        alt.Chart(marker)
        .mark_text(
            align="left",
            baseline="bottom",
            dx=6,
            dy=-6,
            fontSize=int(rendering.get("font_size", 15)),
            color=ink,
        )
        .encode(x=x_axis, y=y_axis, text="label:N")
    )
    return [shade, line, rule, note]


def scan_panel_size(rendering: dict[str, Any]) -> tuple[int, int]:
    """Return the plot area's width and height in pixels (the shared tree size)."""
    return (
        int(rendering.get("panel_width", rendering.get("tree_width", TREE_WIDTH))),
        int(rendering.get("panel_height", rendering.get("tree_height", TREE_HEIGHT))),
    )


def scan_subtitle(
    rendering: dict[str, Any], defaults: list[str], fields: dict[str, Any]
) -> list[str]:
    """Return the subtitle lines: each template is a phrase wrapped on its own.

    The templates come from ``subtitle_templates`` (``defaults`` otherwise) and
    are filled from ``fields``; a phrase wraps to ``subtitle_wrap`` characters
    with balanced lines, so the subtitle fits the panel at the subtitle font size.
    """
    templates = rendering.get("subtitle_templates", defaults)
    phrases = [str(template).format(**fields) for template in templates]
    return wrap_phrases(phrases, int(rendering.get("subtitle_wrap", 62)))


def finish_scan_chart(
    layers: list[Any],
    rendering: dict[str, Any],
    subtitle: list[str],
    *,
    titled: bool = True,
) -> Any:
    """Layer, size and title the chart with the shared configuration.

    ``titled=False`` is the publication variant: no figure title or subtitle.
    The default keeps today's titled chart.
    """
    from ._title_flag import figure_heading

    font_size = int(rendering.get("font_size", 15))
    width, height = scan_panel_size(rendering)
    chart = alt.layer(*layers).properties(width=width, height=height)
    heading = figure_heading(
        str(
            rendering.get(
                "title", "Nominal peaks surviving a persistence threshold"
            )
        ),
        subtitle,
        titled=titled,
    )
    if heading is not None:
        heading["offset"] = int(rendering.get("title_offset", 40))
        chart = chart.properties(title=alt.TitleParams(**heading))
    return (
        chart
        .configure(font=rendering.get("font_family", "Arial, Liberation Sans, Helvetica, sans-serif"))
        .configure_axis(labelFontSize=font_size, titleFontSize=font_size, grid=False)
        .configure_title(
            fontSize=int(rendering.get("heading_font_size", 18)),
            subtitleFontSize=int(rendering.get("subtitle_font_size", 14)),
            anchor="start",
        )
        .configure_view(strokeWidth=0)
    )


def build_bootstrap_band_quantile_scan_figure(
    analysis: dict[str, Any], settings: dict[str, Any]
) -> Any:
    """Draw the survival step plot with the shaded range of thresholds the bootstrap can produce."""
    quantities = analysis["manuscript_quantities"]
    _, rendering, _, _ = biology_renderings(settings, FIGURE_ID)
    cached = analysis["bootstrap_smoothed"]
    scan: pl.DataFrame = analysis["band_quantile_scan"]
    run = scan_run(
        scan,
        analysis["survival"],
        cached.summary["settings"],
        cached.hills.height,
    )
    check_run_against_registry(run, quantities, range_keys=True)
    shown = {
        "draws": quantities.display("bootstrap.draws"),
        "seed": quantities.display("bootstrap.seed"),
        "threshold": quantities.display("bootstrap.persistence_threshold.value"),
        "band_quantile": quantities.display("bootstrap.band_quantile"),
        "count": quantities.display("bootstrap.candidate.after_band_rule.peak_count"),
        "total": quantities.display("bootstrap.candidate.nominal.peak_count"),
        "threshold_min": quantities.display(
            "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_min"
        ),
        "threshold_max": quantities.display(
            "bootstrap.band_quantile_scan.bootstrapped_persistence_threshold_max"
        ),
    }
    x_axis, y_axis = scan_axes(run, rendering)
    marker_text = str(
        rendering.get(
            "marker_label_template",
            "{threshold}, {count} peaks",
        )
    ).format(**shown)
    shade, line, rule, note = scan_run_layers(
        run, rendering, x_axis, y_axis, marker_text
    )
    width, _ = scan_panel_size(rendering)
    axis_layers, _ = top_axis_layers(
        run,
        rendering,
        x_axis,
        scan,
        x_max=x_domain_max(run, rendering),
        width=width,
    )
    note_text = draws_note_text(rendering, shown["draws"] if run["draws"] else None)
    note_layers = (
        [] if note_text is None else [draws_note_layer(note_text, rendering, width=width)]
    )
    dataset = str(rendering.get("dataset_label", "Papkou 2023 Topographer-FDR landscape"))
    subtitle = scan_subtitle(
        rendering,
        [
            (
                "{dataset}; {draws} bootstrap draws, seed {seed}; bootstrapped "
                "persistence threshold {threshold} at band quantile "
                "{band_quantile}, where {count} of {total} nominal peaks survive"
            ),
            (
                "The threshold is twice the radius, the band quantile of the "
                "bootstrap bottleneck distance; shaded: the smallest threshold "
                "the bootstrap can produce ({threshold_min}, band quantile 0) to "
                "the largest ({threshold_max}, band quantile 1). A peak survives "
                "when its persistence is strictly above the threshold."
            ),
        ],
        {"dataset": dataset, **shown},
    )
    return finish_scan_chart(
        [shade, line, rule, note, *note_layers, *axis_layers],
        rendering,
        subtitle,
    )


def _grid_rendering(settings: dict[str, Any]) -> dict[str, Any]:
    """Appearance for one cell: the single-panel table, then the grid table."""
    figures = settings.get("figures", {}).get("figures", {})
    return {**figures.get(FIGURE_ID, {}), **figures.get(GRID_FIGURE_ID, {})}


def _panel_draws(panel: dict[str, Any]) -> int | None:
    """The draw count recorded with a scan panel, or ``None`` when it has none."""
    recorded = panel.get("draws", panel.get("summary_settings", {}).get("n_replicates"))
    return int(recorded) if recorded else None


def grid_draw_notes(panels: list[dict[str, Any]], rendering: dict[str, Any]) -> list[str | None]:
    """Return each panel's draw-count note, in order.

    Every panel prints its own recorded draw count in its top-right corner, so the
    number is read on each panel without a look back at another; a panel without a
    recorded count prints nothing.
    """
    return [
        None if count is None else draws_note_text(rendering, count_label_text(count))
        for count in (_panel_draws(panel) for panel in panels)
    ]


def _panel_run(panel: dict[str, Any]) -> dict[str, Any]:
    """The run of one cell, from its scan tables and recorded settings."""
    return scan_run(
        panel["scan"],
        panel["survival"],
        panel["summary_settings"],
        int(panel.get("total") or panel["survival"]["surviving_peaks"][0]),
    )


def _panel_axis(
    panel: dict[str, Any], rendering: dict[str, Any], x_axis: Any, reserved_rows: int = 0
) -> tuple[list[Any], float]:
    """The band-quantile axis layers and strip height of one cell."""
    size = int(rendering.get("panel_size", 300))
    return top_axis_layers(
        _panel_run(panel),
        rendering,
        x_axis,
        panel["scan"],
        x_max=float(rendering.get("tau_axis_max", 1.5)),
        width=size,
        reserved_rows=reserved_rows,
    )


def _panel_chart(
    panel: dict[str, Any],
    rendering: dict[str, Any],
    *,
    show_x_labels: bool = True,
    draws_note: str | None = None,
    reserved_rows: int = 0,
) -> Any:
    """One cell: the existing survival layers, titled with its graph and FDR row.

    The cell is square (``panel_size``), its x scale is the shared ``[0, tau_axis_max]``
    and it carries no gridlines (``grid`` turns them on) and no axis titles: the grid prints one shared x title and
    one shared y title. Its y scale is its own (the run's peak count). Above the plot
    stands the band-quantile axis (``top_axis_layers``), below the cell's title, and the
    draw-count note (``draws_note``) in its top-right corner when it has one.
    """
    spec = panel["panel"]
    run = _panel_run(panel)
    x_axis, y_axis = scan_axes(
        run,
        rendering,
        shared_x_max=float(rendering.get("tau_axis_max", 1.5)),
        show_titles=False,
        show_x_labels=show_x_labels,
        grid=bool(rendering.get("grid", False)),
    )
    shown = {
        "band_quantile": general_label_text(run["quantile"]),
        "threshold": fixed_label_text(run["tau_star"], 3),
        "count": str(run["count_star"]),
    }
    marker_text = str(
        rendering.get(
            "marker_label_template",
            "{threshold}, {count} peaks",
        )
    ).format(**shown)
    layers = scan_run_layers(run, rendering, x_axis, y_axis, marker_text)
    size = int(rendering.get("panel_size", 300))
    axis_layers, _ = _panel_axis(panel, rendering, x_axis, reserved_rows)
    if draws_note is not None:
        layers.append(draws_note_layer(draws_note, rendering, width=size))
    layers += axis_layers
    title = alt.TitleParams(
        state_label(spec.state),
        anchor="start",
        fontSize=int(rendering.get("heading_font_size", 16)),
        offset=int(rendering.get("panel_title_offset", 4)),
    )
    return alt.layer(*layers).properties(width=size, height=size, title=title)


def _reserved_rows(panels: list[dict[str, Any]], rendering: dict[str, Any]) -> int:
    """The most tick-label rows any cell needs, so every cell's strip is as tall."""
    font_size = float(rendering.get("font_size", 15))
    size = float(rendering.get("panel_size", 300))
    x_max = float(rendering.get("tau_axis_max", 1.5))
    most = 1
    for panel in panels:
        run = _panel_run(panel)
        ticks = top_axis_ticks(panel["scan"], top_axis_quantiles(rendering, run["quantile"]))
        rows = top_axis_label_rows(
            [float(t) / x_max * size for t in ticks["tau"].to_list()],
            ticks["label"].to_list(),
            font_size,
        )
        most = max(most, max(rows) + 1)
    return most


def build_bootstrap_band_quantile_scan_grid(
    panels: list[dict[str, Any]], settings: dict[str, Any]
) -> Any:
    """Draw the scans as a grid: the Papkou column left, the Topographer column right.

    ``panels`` stays in ``PANELS`` order (Papkou, Papkou-FDR, Topographer,
    Topographer-FDR). The BY panels are required; the no-FDR panels are drawn as the top
    row when their scans exist (the 2x2) and left out otherwise (one row of the two BY
    panels). Each cell is titled with its strict state label and the FDR level is printed
    once, as the subtitle (``FDR: BY, q = 0.05``, from the analysis settings). Every cell is
    square (``panel_size``), shares the x scale ``[0, tau_axis_max]`` (tick labels on the
    bottom row only, no gridlines) and keeps its own y scale. One x title sits under the
    grid and one y title to its left. Each cell uses the same layers as the single-panel
    figure. Marker text is taken from that cell's scan table: the manuscript registry holds
    one graph, and a shared registry string would mislabel the others.
    """
    by_panels = [panel for panel in panels if panel["panel"].fdr == "by"]
    no_fdr_panels = [panel for panel in panels if panel["panel"].fdr != "by"]
    if len(by_panels) != 2 or len(no_fdr_panels) not in (0, 2):
        raise ValueError(
            "The band-quantile scan grid needs the two BY panels and either both or "
            "neither of the no-FDR panels."
        )
    rendering = _grid_rendering(settings)
    font_size = int(rendering.get("font_size", 15))
    # Panels in the order drawn: the no-FDR row (when present) on top, then the BY row.
    drawn = [*no_fdr_panels, *by_panels]
    notes = dict(
        zip((id(panel) for panel in drawn), grid_draw_notes(drawn, rendering), strict=True)
    )
    reserved = _reserved_rows(drawn, rendering)

    def cell(panel: dict[str, Any], **extra: Any) -> Any:
        return _panel_chart(
            panel,
            rendering,
            draws_note=notes[id(panel)],
            reserved_rows=reserved,
            **extra,
        )

    rows = []
    if no_fdr_panels:
        rows.append(alt.hconcat(*(cell(panel, show_x_labels=False) for panel in no_fdr_panels)))
    rows.append(alt.hconcat(*(cell(panel) for panel in by_panels)))
    # Scales: x shared by every cell, y independent per cell.
    core = (
        alt.vconcat(*rows)
        .resolve_scale(x="shared", y="independent")
        .properties(
            title=alt.TitleParams(
                str(rendering.get("x_axis_title", "Persistence threshold")),
                orient="bottom",
                anchor="middle",
                fontSize=font_size,
                fontWeight="normal",
            )
        )
    )
    chart = alt.hconcat(core).properties(
        title=alt.TitleParams(
            str(rendering.get("y_axis_title", "Peaks with persistence > threshold")),
            orient="left",
            anchor="middle",
            fontSize=font_size,
            fontWeight="normal",
        )
    )
    heading = rendering.get("title")
    level = fdr_level_text(settings_fdr_q(settings))
    if heading or level:
        title = alt.TitleParams(
            str(heading or ""),
            anchor="start",
            fontSize=int(rendering.get("heading_font_size", 18)),
            **(
                {
                    "subtitle": level,
                    "subtitleFontSize": int(rendering.get("subtitle_font_size", 12)),
                }
                if level
                else {}
            ),
        )
        chart = alt.vconcat(chart).properties(title=title)
    return (
        chart.configure(font=rendering.get("font_family", "Arial, Liberation Sans, Helvetica, sans-serif"))
        .configure_axis(labelFontSize=font_size, titleFontSize=font_size)
        .configure_view(strokeWidth=0)
    )
