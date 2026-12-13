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
ROW_LABELS = ("Recorded stimulation", "10× artifact")
K_VALUES = (0, 2, 5, 10, 20)
METRICS = {"r2": r"$R^2$", "pearson_r": "Pearson’s r", "rmse_cm_s": "RMSE (cm/s)"}
METRIC_COLUMNS = [f"{metric}_{axis}" for metric in METRICS for axis in ("vx", "vy", "mean")]
BOOT_SEED, BOOT_REPS = 18203, 10000
MODEL_ORDER = (
    "gru_archived",
    "mlp_off",
    "transformer_final",
    "labels_only",
    "ridge_task5_refit",
)
MODEL_STYLES = {
    "gru_archived": ("GRU ensemble", "#0072B2", "^", "-"),
    "mlp_off": ("MLP ensemble (OFF)", "#D55E00", "s", (0, (4, 1.7))),
    "transformer_final": ("Final Transformer ensemble", "#009E73", "o", "-"),
    "labels_only": ("Labels-only", "#464646", None, (0, (3, 2.1))),
    "ridge_task5_refit": ("Ridge (within ON)", "#7A5195", "D", (0, (4.8, 1.4, 1, 1.4))),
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
            "svg.hashsalt": "eecs182-principal-fig3",
            "mathtext.fontset": "stix",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": "#18282d",
            "axes.labelcolor": "#18282d",
        }
    )


def summarize_draws(draws):
    group_columns = [
        "model",
        "aggregation",
        "query_data",
        "k",
        "context_source",
        "session",
        "off_reference",
        "am_freq_hz",
    ]
    per_session = draws.groupby(group_columns)[METRIC_COLUMNS].mean()
    per_session["n_draws"] = draws.groupby(group_columns).size()
    per_session = per_session.reset_index()
    estimates = []
    for frequency in ("pooled", 3, 20):
        sessions = (
            per_session
            if frequency == "pooled"
            else per_session[per_session.am_freq_hz.eq(frequency)]
        )
        days = sorted(sessions.off_reference.unique())
        day_draws = np.random.default_rng(BOOT_SEED).integers(
            len(days), size=(BOOT_REPS, len(days))
        )
        for (model, aggregation, query_data, k, context_source), rows in sessions.groupby(
            group_columns[:5]
        ):
            by_day = rows.groupby("off_reference")
            sums = by_day[METRIC_COLUMNS].sum().reindex(days)
            counts = by_day.size().reindex(days)
            assert not sums.isna().any().any() and not counts.isna().any()
            assert rows.n_draws.nunique() == 1
            boot_means = (
                sums.to_numpy()[day_draws].sum(axis=1)
                / counts.to_numpy()[day_draws].sum(axis=1)[:, None]
            )
            lows, highs = np.percentile(boot_means, [2.5, 97.5], axis=0)
            for index, column in enumerate(METRIC_COLUMNS):
                estimates.append(
                    dict(
                        model=model,
                        aggregation=aggregation,
                        frequency_hz=frequency,
                        query_data=query_data,
                        k=k,
                        context_source=context_source,
                        metric=column,
                        value=rows[column].mean(),
                        ci_low=lows[index],
                        ci_high=highs[index],
                        n_sessions=len(rows),
                        n_days=len(days),
                        n_draws=int(rows.n_draws.iloc[0]),
                        day_ids="|".join(days),
                        n_boot=BOOT_REPS,
                        bootstrap_seed=BOOT_SEED,
                        mask="common",
                        test_status="exploratory",
                    )
                )
    return per_session, pd.DataFrame(estimates)


def make_legend_handle(model, label=False):
    name, color, marker, line_style = MODEL_STYLES[model]
    return Line2D(
        [0],
        [0],
        lw=1.05,
        linestyle=line_style,
        color=color,
        marker=marker,
        markersize=3.45,
        markeredgewidth=0.55,
        label=name if label else None,
    )


def plot_figure(summary, frequency, stem, output_dir):
    models = [model for model in MODEL_ORDER if model in set(summary.model)]
    frequency_summary = summary[summary.frequency_hz.eq(frequency)]
    fig = plt.figure(figsize=(5.5, 3.87), facecolor="white")
    fig.legend(
        handles=[make_legend_handle(model, label=True) for model in models],
        loc="upper center",
        bbox_to_anchor=(0.513, 0.982),
        ncol=3,
        frameon=False,
        borderaxespad=0,
        labelspacing=0.39,
        fontsize=8.0,
        handlelength=1.7,
        handletextpad=0.38,
        columnspacing=1.15,
    )
    for i, (query_data, row_label) in enumerate(zip(QUERY_INPUTS, ROW_LABELS)):
        y = (0.540, 0.132)[i]
        fig.text(0.515, y + 0.281, row_label, ha="center", fontsize=9.1)
        for j, (metric, label) in enumerate(METRICS.items()):
            left = 0.125 + j * 0.305
            ax = fig.add_axes((left, y, 0.220, 0.236))
            metric_rows = summary[summary.metric.eq(metric + "_mean")]
            low, high = metric_rows.ci_low.min(), metric_rows.ci_high.max()
            pad = (high - low) * 0.055
            ax.set_ylim(low - pad, high + pad)
            points = frequency_summary[
                frequency_summary.query_data.eq(query_data)
                & frequency_summary.metric.eq(metric + "_mean")
            ]
            for model in models:
                _, color, marker, line_style = MODEL_STYLES[model]
                series = points[points.model.eq(model)].set_index("k").reindex(K_VALUES)
                present = series.value.notna()
                x = series.index.to_numpy()
                ax.vlines(
                    x[present],
                    series.loc[present, "ci_low"],
                    series.loc[present, "ci_high"],
                    color=color,
                    alpha=0.54,
                    lw=0.69,
                    zorder=2,
                )
                ax.plot(
                    x,
                    series.value,
                    color=color,
                    marker=marker,
                    linestyle=line_style,
                    lw=1.05,
                    markersize=3.45,
                    markeredgewidth=0.55,
                    zorder=3,
                )
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#556368")
                ax.spines[side].set_linewidth(0.55)
            ax.grid(axis="y", color="#e4e9e8", lw=0.48)
            ax.set_axisbelow(True)
            ax.set_xticks(K_VALUES)
            ax.set_xlim(-0.75, 20.75)
            if metric == "r2":
                ax.set_yticks([-0.05, 0.10, 0.25, 0.40])
                ax.axhline(0, color="#a7b2b2", lw=0.52, linestyle=":", zorder=1)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(length=2.5, width=0.55, pad=2)
            ax.set_ylabel(label, labelpad=2)
            ax.text(
                -0.055,
                1.059,
                chr(ord("A") + 3 * i + j),
                transform=ax.transAxes,
                fontsize=10.5,
                weight="bold",
                ha="left",
            )
    fig.text(0.525, 0.040, r"Number of labeled calibration trials, $k$", ha="center", fontsize=9)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    assert -0.01 <= box.x0 < box.x1 <= 5.51 and -0.01 <= box.y0 < box.y1 <= 3.88, box
    for extension in ("pdf", "svg", "png"):
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if extension == "pdf"
            else {"Date": None}
            if extension == "svg"
            else None
        )
        fig.savefig(
            output_dir / f"{stem}.{extension}", dpi=600, facecolor="white", metadata=metadata
        )
    plt.close(fig)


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
    draws = read_csv("matched_per_draw.csv")
    _, summary = summarize_draws(draws)
    configure_fonts()
    for frequency, stem in (("pooled", "figure3"), (3, "figure3_3hz"), (20, "figure3_20hz")):
        plot_figure(summary, frequency, stem, args.output_dir)


if __name__ == "__main__":
    main()
