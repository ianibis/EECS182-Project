#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "figures" / "source_data"
OUTPUT_DIR = ROOT / "reports" / "figures"
OFF, ON, PARRM_ON, ARTIFACT_10X = "recorded_off", "recorded_on", "parrm_cleaned_on", "parrm_amp10"
CONDITIONS = (OFF, ON, PARRM_ON)
LABELS = {OFF: "OFF", ON: "Recorded ON", PARRM_ON: "PARRM ON", ARTIFACT_10X: "10× artifact"}
COLORS = {OFF: "#232a2c", ON: "#8c472b", PARRM_ON: "#20665e", ARTIFACT_10X: "#5e4a79"}
LINE_STYLES = {
    OFF: (0, (1.1, 1.6)),
    ON: "-",
    PARRM_ON: (0, (5, 2.4)),
    ARTIFACT_10X: (0, (5, 2, 1.1, 2)),
}
MARKERS = {OFF: "o", ON: "s", PARRM_ON: "^"}
METRICS = {"r2": "R²", "pearson_r": "Pearson’s r", "rmse_cm_s": "RMSE (cm/s)"}
METRIC_COLUMNS = [f"{metric}_{axis}" for metric in METRICS for axis in ("vx", "vy", "mean")]
BOOT_SEED, BOOT_REPS = 18202, 10000
TRACE_DURATION_S, MAX_SPECTRUM_HZ = 1.0, 150


def configure_fonts():
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(path))
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next(
        name
        for name in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif", "STIXGeneral")
        if name in available
    )
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "eecs182-figure2",
            "mathtext.fontset": "stix",
            "text.color": "#17282e",
        }
    )


def summarize_pairs(pairs):
    contrasts = {
        "ON minus OFF": (ON, OFF),
        "PARRM minus OFF": (PARRM_ON, OFF),
        "PARRM minus ON": (PARRM_ON, ON),
    }
    session_keys = ["on_session", "reference_day", "date", "frequency_hz"]
    wide = pairs.pivot(index=session_keys, columns="condition", values=METRIC_COLUMNS)
    series_scores = {condition: wide.xs(condition, axis=1, level=1) for condition in CONDITIONS}
    for name, (after, before) in contrasts.items():
        series_scores[name] = series_scores[after] - series_scores[before]
    estimates = []
    for frequency in ("pooled", 3, 20):
        sessions = (
            wide
            if frequency == "pooled"
            else wide[wide.index.get_level_values("frequency_hz") == frequency]
        )
        days = sorted(sessions.index.get_level_values("reference_day").unique())
        day_draws = np.random.default_rng(BOOT_SEED).integers(
            len(days), size=(BOOT_REPS, len(days))
        )
        for name, scores in series_scores.items():
            values = scores.loc[sessions.index, METRIC_COLUMNS]
            by_day = values.groupby(level="reference_day")
            sums = by_day.sum().reindex(days).to_numpy()
            counts = by_day.size().reindex(days).to_numpy()
            boot_means = sums[day_draws].sum(axis=1) / counts[day_draws].sum(axis=1)[:, None]
            lows, highs = np.percentile(boot_means, [2.5, 97.5], axis=0)
            for column, mean, low, high in zip(METRIC_COLUMNS, values.mean(), lows, highs):
                estimates.append(
                    dict(
                        frequency_hz=frequency,
                        series=name,
                        metric=column,
                        estimate=mean,
                        ci_low=low,
                        ci_high=high,
                        n_paired_sessions=len(values),
                        n_days=len(days),
                        n_boot=BOOT_REPS,
                        bootstrap_seed=BOOT_SEED,
                        k=0,
                        mask="common",
                        test_status="exploratory",
                    )
                )
    return pd.DataFrame(estimates)


def save_figure(fig, directory, name, dpi):
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    if not (
        -0.01 <= box.x0 and box.x1 <= width + 0.01 and -0.01 <= box.y0 and box.y1 <= height + 0.01
    ):
        raise ValueError(f"Artwork crosses the page edge: {name}, {box.bounds}")
    for extension in ("pdf", "svg", "png"):
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if extension == "pdf"
            else {"Date": None}
            if extension == "svg"
            else None
        )
        fig.savefig(
            directory / f"{name}.{extension}", facecolor="white", dpi=dpi, metadata=metadata
        )
    plt.close(fig)


def style_axes(ax, letter):
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_linewidth(0.55)
        ax.spines[edge].set_color("#56686b")
    ax.tick_params(length=2.5, width=0.55, pad=2)
    ax.text(-0.15, 1.06, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold")


def add_legend(fig, conditions, y):
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=COLORS[condition],
                ls=LINE_STYLES[condition],
                lw=1.12,
                label=LABELS[condition],
            )
            for condition in conditions
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.54, y),
        borderaxespad=0,
        handletextpad=0.45,
        handlelength=2.35,
        columnspacing=1.45,
        fontsize=8.3,
        ncol=len(conditions),
    )


def plot_trace(ax, trace, frequency, letter, limits, conditions=CONDITIONS):
    for condition in conditions:
        rows = trace[(trace.frequency_hz == frequency) & trace.condition.eq(condition)]
        ax.plot(
            rows.time_from_go_s,
            rows.lfp_uv,
            color=COLORS[condition],
            ls=LINE_STYLES[condition],
            lw=0.62,
        )
    ax.set(xlim=(0, TRACE_DURATION_S), ylim=limits, xticks=[0, 0.5, 1])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
    ax.set_xlabel("Time from go (s)", labelpad=1)
    ax.set_ylabel("LFP (µV)", labelpad=1)
    ax.set_title(f"{frequency} Hz AM", fontsize=9, pad=3)
    style_axes(ax, letter)


def plot_spectrum(ax, spectra, examples, frequency, letter, limits):
    for condition in CONDITIONS:
        rows = spectra[
            (spectra.frequency_hz == frequency)
            & spectra.condition.eq(condition)
            & spectra.displayed
        ]
        ax.plot(
            rows.frequency_bin_hz,
            rows.psd_uv2_per_hz,
            color=COLORS[condition],
            ls=LINE_STYLES[condition],
            lw=0.77,
        )
    ax.set(xlim=(0, MAX_SPECTRUM_HZ), ylim=limits, yscale="log", xticks=[0, 50, 100, 150])
    ax.set_xlabel("Frequency (Hz)", labelpad=1)
    ax.set_ylabel("PSD (µV²/Hz)", labelpad=1)
    ax.yaxis.set_major_locator(LogLocator(numticks=4))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axvline(frequency, color="#8c9999", lw=0.56, linestyle=(0, (2, 2)), zorder=-1)
    reduction = 100 * (
        1 - examples.loc[examples.frequency_hz.eq(frequency), "am_clean_over_raw"].iat[0]
    )
    ax.text(
        0.965,
        0.79,
        f"AM bin: −{reduction:.1f}%",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
    )
    style_axes(ax, letter)


def plot_decoding(ax, pairs, summary, metric, letter):
    column = metric + "_mean"
    daily = (
        pairs.groupby(["reference_day", "condition"])[column]
        .mean()
        .unstack()
        .reindex(columns=CONDITIONS)
    )
    for _, day_means in daily.iterrows():
        ax.plot(range(3), day_means, color="#a1aaab", alpha=0.75, lw=0.53, zorder=1)
    estimates = summary[(summary.frequency_hz == "pooled") & summary.metric.eq(column)].set_index(
        "series"
    )
    for i, condition in enumerate(CONDITIONS):
        result = estimates.loc[condition]
        y = result.estimate
        ax.errorbar(
            i,
            y,
            yerr=[[y - result.ci_low], [result.ci_high - y]],
            color=COLORS[condition],
            fmt=MARKERS[condition],
            markersize=4,
            elinewidth=0.82,
            capsize=2,
            capthick=0.75,
            zorder=3,
        )
    ax.set_xlim(-0.24, 2.24)
    ax.set_xticks(range(3), ["OFF", "ON", "PARRM"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_title(METRICS[metric], fontsize=9, pad=3)
    style_axes(ax, letter)


def render_figures(output_dir, trace, spectra, examples, pairs, summary, dpi):
    trace_bound = np.abs(trace[trace.condition.isin(CONDITIONS)].lfp_uv).max() * 1.025
    artifact_bound = np.abs(trace.lfp_uv).max() * 1.025
    psd_values = spectra.loc[spectra.displayed, "psd_uv2_per_hz"]
    psd_limits = (psd_values.min() * 0.8, psd_values.max() * 1.35)
    trace_limits = (-trace_bound, trace_bound)

    fig = plt.figure(figsize=(5.5, 4.06))
    for i, frequency in enumerate((3, 20)):
        x = 0.114 + i * 0.46
        trace_ax = fig.add_axes((x, 0.727, 0.389, 0.175))
        spectrum_ax = fig.add_axes((x, 0.430, 0.389, 0.19))
        plot_trace(trace_ax, trace, frequency, "AB"[i], trace_limits)
        plot_spectrum(spectrum_ax, spectra, examples, frequency, "CD"[i], psd_limits)
        if i:
            for ax in (trace_ax, spectrum_ax):
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
    for j, metric in enumerate(METRICS):
        plot_decoding(
            fig.add_axes((0.115 + j * 0.308, 0.090, 0.236, 0.228)),
            pairs,
            summary,
            metric,
            "EFG"[j],
        )
    fig.text(0.037, 0.204, "Decoding performance", rotation=90, va="center", ha="center")
    add_legend(fig, CONDITIONS, 0.984)
    save_figure(fig, output_dir, "figure2", dpi)

    panels_dir = output_dir / "panels"
    panels_dir.mkdir(exist_ok=True)
    for i, frequency in enumerate((3, 20)):
        for is_spectrum in (False, True):
            panel, ax = plt.subplots(figsize=(3.20, 1.76))
            panel.subplots_adjust(left=0.205, bottom=0.255, right=0.95, top=0.77)
            if is_spectrum:
                plot_spectrum(ax, spectra, examples, frequency, "CD"[i], psd_limits)
                ax.set_title(f"{frequency} Hz AM", fontsize=9, pad=3)
            else:
                plot_trace(ax, trace, frequency, "AB"[i], trace_limits)
            add_legend(panel, CONDITIONS, 0.974)
            save_figure(panel, panels_dir, f"panel_{'CD'[i] if is_spectrum else 'AB'[i]}", dpi)
    for j, metric in enumerate(METRICS):
        panel, ax = plt.subplots(figsize=(1.9, 1.54))
        panel.subplots_adjust(left=0.26, bottom=0.23, right=0.94, top=0.79)
        plot_decoding(ax, pairs, summary, metric, "EFG"[j])
        save_figure(panel, panels_dir, f"panel_{'EFG'[j]}", dpi)

    artifact_fig = plt.figure(figsize=(5.5, 1.85))
    artifact_conditions = (ON, PARRM_ON, ARTIFACT_10X)
    for i, frequency in enumerate((3, 20)):
        ax = artifact_fig.add_axes((0.115 + i * 0.46, 0.26, 0.39, 0.49))
        plot_trace(
            ax,
            trace,
            frequency,
            "AB"[i],
            (-artifact_bound, artifact_bound),
            artifact_conditions,
        )
        if i:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
    add_legend(artifact_fig, artifact_conditions, 0.98)
    save_figure(artifact_fig, output_dir, "figure2_10x_traces", dpi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    def read_csv(name):
        path = args.source_dir / name
        if not path.is_file():
            parser.error(f"Missing original figure data: {path}")
        return pd.read_csv(path, float_precision="round_trip")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace = read_csv("lfp_traces.csv")
    spectra = read_csv("saved_spectra.csv")
    examples = read_csv("signal_examples.csv")
    pairs = read_csv("ridge_pairs.csv")
    summary = summarize_pairs(pairs)
    configure_fonts()
    render_figures(args.output_dir, trace, spectra, examples, pairs, summary, args.dpi)


if __name__ == "__main__":
    main()
