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
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "figures" / "source_data"
OUTPUT_DIR = ROOT / "reports" / "figures"

QUERY_INPUTS = ("recorded_on", "parrm_amp10")
CONTROLS = ("own", "rotated", "off", "labels")
METRICS = {"r2": r"$R^2$", "pearson_r": "Pearson’s r", "rmse_cm_s": "RMSE (cm/s)"}
METRIC_COLUMNS = [f"{metric}_{axis}" for metric in METRICS for axis in ("vx", "vy", "mean")]
BOOT_REPS, BOOT_SEED = 10000, 18203
CONTROL_STYLES = {
    "own": ("Correct ON", "#009E73", "o"),
    "rotated": ("Rotated ON LFP", "#626d7d", "^"),
    "off": ("Same-day OFF", "#4c6170", "s"),
    "labels": ("Labels-only", "#414141", "D"),
}
TRACE_STYLES = {
    "actual": ("Actual", "#18282d", "-"),
    "own": ("Final Transformer ensemble", "#009E73", (0, (5, 1.5, 1, 1.5))),
    "labels": ("Labels-only", "#4c4c4c", (0, (3.3, 2.1))),
}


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
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "eecs182-f4",
            "mathtext.fontset": "stix",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": "#18282d",
        }
    )


def bootstrap_day_interval(scores, day_level="off_reference"):
    by_day = scores.groupby(level=day_level)
    sums = by_day.sum().to_numpy()
    counts = by_day.size().to_numpy()
    day_draws = np.random.default_rng(BOOT_SEED).integers(
        len(counts), size=(BOOT_REPS, len(counts))
    )
    boot_means = sums[day_draws].sum(axis=1) / counts[day_draws].sum(axis=1)[:, None]
    lows, highs = np.percentile(boot_means, [2.5, 97.5], axis=0)
    return scores.mean().to_numpy(), lows, highs


def summarize_controls(table, controls, columns):
    session_keys = ["session", "off_reference"]
    estimates = []
    for query_data, group in table.groupby("query_data"):
        per_session = group.pivot(index=session_keys, columns="control", values=columns)
        assert len(per_session) == 14 and not per_session.isna().any().any()
        for control in controls:
            control_scores = per_session.xs(control, axis=1, level="control")[columns]
            series = {"condition": control_scores}
            if control != "own" and "own" in controls:
                series["control minus correct ON"] = (
                    control_scores - per_session.xs("own", axis=1, level="control")[columns]
                )
            for estimate_type, scores in series.items():
                means, lows, highs = bootstrap_day_interval(scores)
                for column, mean, low, high in zip(columns, means, lows, highs):
                    estimates.append(
                        dict(
                            query_data=query_data,
                            control=control,
                            estimate_type=estimate_type,
                            metric=column,
                            value=mean,
                            ci_low=low,
                            ci_high=high,
                            n_sessions=len(per_session),
                            n_days=group.off_reference.nunique(),
                            bootstrap_seed=BOOT_SEED,
                            n_boot=BOOT_REPS,
                        )
                    )
    return pd.DataFrame(estimates)


def style_axes(ax, letter):
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_linewidth(0.55)
        ax.spines[edge].set_color("#617172")
    ax.tick_params(length=2.5, width=0.55, pad=2)
    ax.text(-0.09, 1.065, letter, transform=ax.transAxes, weight="bold", fontsize=10.5)


def render_figure(output_dir, trace, summary):
    fig = plt.figure(figsize=(5.5, 3.65), facecolor="white")
    trace_handles = [
        Line2D([0], [0], label=label, color=color, linestyle=line_style, lw=1.1)
        for label, color, line_style in TRACE_STYLES.values()
    ]
    fig.legend(
        handles=trace_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.983),
        ncol=3,
        frameon=False,
        borderaxespad=0,
        fontsize=8,
        handlelength=1.9,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    limit = np.abs(trace.loc[trace.valid, "velocity_cm_s"]).max() * 1.08
    for j, axis in enumerate(("vx", "vy")):
        ax = fig.add_axes((0.123 + j * 0.452, 0.624, 0.363, 0.248))
        for name, (_, color, line_style) in TRACE_STYLES.items():
            rows = trace[trace.axis.eq(axis) & trace.series.eq(name)]
            ax.plot(
                rows.time_from_go_s,
                rows.velocity_cm_s.where(rows.valid),
                color=color,
                ls=line_style,
                lw=1.07,
            )
        ax.axvline(0, color="#8f9999", ls=":", lw=0.58, zorder=-1)
        ax.set(xlim=(-0.5, 1.5), xticks=[-0.5, 0, 0.5, 1, 1.5], ylim=(-limit, limit))
        ax.set_ylabel(r"$v_x$ (cm/s)" if j == 0 else r"$v_y$ (cm/s)", labelpad=2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        style_axes(ax, "AB"[j])
    fig.text(0.530, 0.522, "Time from go (s)", ha="center", fontsize=9)

    control_handles = [
        Line2D(
            [0],
            [0],
            label=label,
            color=color,
            marker=marker,
            linestyle="None",
            markersize=3.45,
            markeredgewidth=0.55,
        )
        for label, color, marker in CONTROL_STYLES.values()
    ]
    fig.legend(
        handles=control_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.445),
        ncol=4,
        frameon=False,
        borderaxespad=0,
        fontsize=8,
        handlelength=1.0,
        columnspacing=0.98,
        handletextpad=0.38,
    )
    for j, (metric, label) in enumerate(METRICS.items()):
        ax = fig.add_axes((0.124 + j * 0.305, 0.107, 0.218, 0.246))
        metric_rows = summary[
            summary.metric.eq(metric + "_mean") & summary.estimate_type.eq("condition")
        ]
        for input_index, query_data in enumerate(QUERY_INPUTS):
            for control_index, control in enumerate(CONTROLS):
                estimate = metric_rows[
                    metric_rows.query_data.eq(query_data) & metric_rows.control.eq(control)
                ].iloc[0]
                _, color, marker = CONTROL_STYLES[control]
                x = input_index + (control_index - 1.5) * 0.185
                ax.vlines(x, estimate.ci_low, estimate.ci_high, color=color, lw=0.73, alpha=0.87)
                ax.plot(
                    x,
                    estimate.value,
                    color=color,
                    marker=marker,
                    markersize=3.55,
                    markeredgewidth=0.50,
                    ls="None",
                )
        low, high = metric_rows.ci_low.min(), metric_rows.ci_high.max()
        pad = (high - low) * 0.07
        ax.set(xlim=(-0.44, 1.44), ylim=(low - pad, high + pad), xticks=[0, 1])
        ax.set_xticklabels(["Recorded", "10× artifact"], fontsize=8)
        ax.set_ylabel(label, labelpad=2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", color="#e7eaea", lw=0.48)
        ax.set_axisbelow(True)
        style_axes(ax, "CDE"[j])
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    assert -0.01 <= box.x0 < box.x1 <= 5.51 and -0.01 <= box.y0 < box.y1 <= 3.66, box
    for extension in ("pdf", "svg", "png"):
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if extension == "pdf"
            else {"Date": None}
            if extension == "svg"
            else None
        )
        fig.savefig(
            output_dir / f"figure4.{extension}", dpi=600, metadata=metadata, facecolor="white"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    def read_csv(name):
        path = args.source_dir / name
        if not path.is_file():
            parser.error(f"Missing original figure data: {path}")
        return pd.read_csv(path, float_precision="round_trip")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace = read_csv("trace_source_data.csv")
    controls = read_csv("control_per_session.csv")
    summary = summarize_controls(controls, CONTROLS, METRIC_COLUMNS)
    configure_fonts()
    render_figure(args.output_dir, trace, summary)


if __name__ == "__main__":
    main()
