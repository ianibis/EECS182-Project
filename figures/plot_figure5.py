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

MODELS = ("original", "calibrated", "final")
QUERY_INPUTS = ("recorded_on", "parrm_amp10")
ROW_LABELS = ("Recorded stimulation", "10× artifact")
METRICS = {"r2": r"$R^2$", "pearson_r": "Pearson’s r", "rmse_cm_s": "RMSE (cm/s)"}
METRIC_COLUMNS = [f"{metric}_{axis}" for metric in METRICS for axis in ("vx", "vy", "mean")]
K_VALUES = (0, 2, 5, 10, 20)
DRAW_IDS = {2: (0, 1, 2), 5: (0, 1, 2), 10: (0, 1, 2), 20: (0,)}
SEEDS = tuple(range(1, 6))
BOOT_SEED, BOOT_REPS = 18203, 10000
MODEL_STYLES = {
    "original": ("Original Transformer", "#566877", "s", "-"),
    "calibrated": ("Transformer + ridge", "#8a5b83", "^", "--"),
    "final": ("Transformer + ridge + jitter", "#009E73", "o", "-."),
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
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "eecs182-fig5",
            "mathtext.fontset": "stix",
            "text.color": "#18282d",
        }
    )


def bootstrap_day_interval(scores):
    by_day = scores.groupby(level="off_reference")
    sums = by_day.sum().to_numpy()
    counts = by_day.size().to_numpy()
    assert len(counts) == 5
    day_draws = np.random.default_rng(BOOT_SEED).integers(
        len(counts), size=(BOOT_REPS, len(counts))
    )
    boot_means = sums[day_draws].sum(axis=1) / counts[day_draws].sum(axis=1)[:, None]
    return scores.mean().to_numpy(), *np.percentile(boot_means, [2.5, 97.5], axis=0)


def summarize_scores(scores):
    keys = ["session", "off_reference", "query_data", "k"]
    sessions = scores.groupby([*keys, "model"])[METRIC_COLUMNS].mean().reset_index()
    pairs = scores.pivot(index=[*keys, "draw", "seed"], columns="model", values=METRIC_COLUMNS)
    assert not pairs.isna().any().any()
    paired_differences = {
        f"{after} minus {before}": (
            pairs.xs(after, axis=1, level="model")[METRIC_COLUMNS]
            - pairs.xs(before, axis=1, level="model")[METRIC_COLUMNS]
        )
        .groupby(level=keys)
        .mean()
        for after, before in (("calibrated", "original"), ("final", "calibrated"))
    }

    conditions, differences = [], []
    for (query_data, k), group in sessions.groupby(["query_data", "k"], sort=False):
        by_model = {
            name: rows.set_index(["session", "off_reference"])[METRIC_COLUMNS]
            for name, rows in group.groupby("model")
        }
        contrasts = {
            name: values.xs((query_data, k), level=("query_data", "k"))
            for name, values in paired_differences.items()
        }
        for destination, estimate_type, series in (
            (conditions, "condition", by_model),
            (differences, "paired difference", contrasts),
        ):
            for name, values in series.items():
                assert len(values) == 14
                means, lows, highs = bootstrap_day_interval(values)
                for column, mean, low, high in zip(METRIC_COLUMNS, means, lows, highs):
                    destination.append(
                        dict(
                            query_data=query_data,
                            series=name,
                            estimate_type=estimate_type,
                            metric=column,
                            value=mean,
                            ci_low=low,
                            ci_high=high,
                            n_sessions=len(values),
                            n_days=5,
                            n_seeds=len(SEEDS),
                            k=k,
                            n_draws_per_session=len(DRAW_IDS[k]),
                            draw_ids="|".join(map(str, DRAW_IDS[k])),
                            context_source="on",
                            mask="common",
                            test_status="exploratory",
                            aggregation="matched individual scores averaged within session",
                            n_boot=BOOT_REPS,
                            bootstrap_seed=BOOT_SEED,
                            plotted=estimate_type == "condition" and column.endswith("_mean"),
                        )
                    )
    return sessions, pd.DataFrame(conditions), pd.DataFrame(differences)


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


def render_figure(summary, output_dir):
    fig = plt.figure(figsize=(5.5, 3.87), facecolor="white")
    fig.legend(
        handles=[make_legend_handle(model, label=True) for model in MODELS],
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
            points = metric_rows[metric_rows.query_data.eq(query_data)]
            for model in MODELS:
                _, color, marker, line_style = MODEL_STYLES[model]
                series = points[points.series.eq(model)].set_index("k").reindex(K_VALUES)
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
            if metric == "r2" and low < 0 < high:
                ax.axhline(0, color="#a7b2b2", lw=0.52, linestyle=":", zorder=1)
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
            output_dir / f"figure5.{extension}", dpi=600, facecolor="white", metadata=metadata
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
    scores = read_csv("figure5_curve_per_seed.csv")
    _, summary, _ = summarize_scores(scores)
    configure_fonts()
    render_figure(summary, args.output_dir)


if __name__ == "__main__":
    main()
