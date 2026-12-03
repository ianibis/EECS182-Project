#!/usr/bin/env python3
"""Draw the principal EECS182 few-shot comparison from verified saved outputs."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent

INPUTS = ("recorded_on", "parrm_amp10")
ROW_LABELS = ("Recorded stimulation", "10× artifact")
KS = (0, 2, 5, 10, 20)
METRICS = {"r2":r"$R^2$", "pearson_r":"Pearson’s r", "rmse_cm_s":"RMSE (cm/s)"}
FIELDS = [f"{m}_{axis}" for m in METRICS for axis in ("vx","vy","mean")]
KEY = ["session","off_reference","am_freq_hz","query_data","query_trial_ids","k","repeat",
       "context_source","context_session","context_data","context_trial_ids"]
BOOT_SEED, BOOT_REPS = 18203, 10000
POTENTIAL = ("ridge_task5_refit", "gru_archived", "mlp_off", "eegnet",
             "eegnet_lora_ensemble", "transformer_final", "labels_only")
# Color is supported by distinct marker shapes and patterns for grayscale.
STYLE = {
    "gru_archived": ("GRU", "#0072B2", "^", "-"),
    "mlp_off": ("MLP", "#D55E00", "s", (0,(4,1.7))),
    "transformer_final": ("Transformer", "#009E73", "o", "-"),
    "labels_only": ("Labels-only", "#464646", None, (0,(3,2.1))),
    "ridge_task5_refit": ("Ridge", "#7A5195", "D", (0,(4.8,1.4,1,1.4))),
    "eegnet": ("EEGNet", "#785EF0", "v", "None"),
    "eegnet_lora_ensemble": ("EEGNet-LoRA", "#CC79A7", "P", "--"),
}



def configure_fonts():
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(path))
    available = {item.name for item in font_manager.fontManager.ttflist}
    face = next(name for name in ("Times New Roman","TeX Gyre Termes","Liberation Serif","STIXGeneral")
                if name in available)
    plt.rcParams.update({"font.family":face,"font.size":9,"pdf.fonttype":42,
                         "svg.fonttype":"none","svg.hashsalt":"eecs182-principal-fig3",
                         "mathtext.fontset":"stix","axes.labelsize":9,
                         "xtick.labelsize":8,"ytick.labelsize":8,
                         "text.color":"#18282d","axes.labelcolor":"#18282d"})


def summarize(data):
    groups=["model","aggregation","query_data","k","context_source","session","off_reference","am_freq_hz"]
    data = data[data.model.isin(POTENTIAL)].copy()
    if not data["mask"].eq("common").all():
        raise ValueError("Figure 3 source includes non-common masks; inspect before combining")
    data["context_source"] = data["context_source"].fillna("none")
    per_session=data.groupby(groups)[FIELDS].mean()
    per_session["n_draws"]=data.groupby(groups).size()
    per_session=per_session.reset_index()
    out=[]
    for freq in ("pooled",3,20):
        use=per_session if freq=="pooled" else per_session[per_session.am_freq_hz.eq(freq)]
        days=sorted(use.off_reference.unique())
        plan=np.random.default_rng(BOOT_SEED).integers(len(days),size=(BOOT_REPS,len(days)))
        for (model,group,variant,k,context),rows in use.groupby(groups[:5]):
            daily=rows.groupby("off_reference")
            sums=daily[FIELDS].sum().reindex(days)
            size=daily.size().reindex(days)
            assert not sums.isna().any().any() and not size.isna().any()
            assert rows.n_draws.nunique()==1
            boot=sums.to_numpy()[plan].sum(axis=1)/size.to_numpy()[plan].sum(axis=1)[:,None]
            low,high=np.percentile(boot,[2.5,97.5],axis=0)
            for index,field in enumerate(FIELDS):
                out.append(dict(model=model,aggregation=group,frequency_hz=freq,
                                query_data=variant,k=k,context_source=context,metric=field,
                                value=rows[field].mean(),ci_low=low[index],ci_high=high[index],
                                n_sessions=len(rows),n_days=len(days),n_draws=int(rows.n_draws.iloc[0]),
                                day_ids="|".join(days),n_boot=BOOT_REPS,bootstrap_seed=BOOT_SEED,
                                mask="common",test_status="exploratory"))
    return per_session,pd.DataFrame(out)


def marker_line(model, label=False):
    name,color,marker,style=STYLE[model]
    return Line2D([0],[0],lw=1.05,linestyle=style,color=color,marker=marker,markersize=3.45,
                  markerfacecolor="none" if model == "eegnet" else color,
                  markeredgewidth=.85 if model == "eegnet" else .55,label=name if label else None)



def set_metric_axis(ax, points, metric):
    """Determine a metric scale from all supplied values and intervals."""
    values = points[["value", "ci_low", "ci_high"]].to_numpy(dtype=float).ravel()
    values = values[np.isfinite(values)]
    if not len(values):
        return
    lo, hi = float(values.min()), float(values.max())
    if metric == "r2":
        lo, hi = min(lo, 0), max(hi, 0)
    nonlinear = metric == "r2" and lo < -0.5 and abs(lo) > 2 * max(hi, .2)
    if nonlinear:
        # Linear near zero, logarithmic in the extreme tails. Keep ticks in
        # original R2 units and enforce a minimum visual separation.
        ax.set_yscale("symlog", linthresh=.25, linscale=1)
        transform = ax.yaxis.get_transform()
        limits = transform.transform(np.array([lo, hi]))
        span = max(limits[1] - limits[0], .05)
        limits += np.array([-.07, .07]) * span
        lower = transform.inverted().transform(limits)[0]
        upper = min(1., hi + .08 * max(hi, .25))
        ax.set_ylim(lower, upper)
        limits = transform.transform(np.array([lower, upper]))
        candidates = [0., -.1, .1, -.2, .2, -.3, .3, -.4, .4, -.5, .5]
        for exponent in range(0, 8):
            candidates.extend([-m * 10.**exponent for m in (1, 2, 5)])
            candidates.extend([m * 10.**exponent for m in (1, 2, 5)])
        # Include representative extremes first, then zero, then other ticks.
        visible = [v for v in set(candidates) if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
        ordered = [0., min(visible), max(visible)] + sorted(visible, key=lambda x: (abs(x), x))
        ticks, positions = [], []
        for v in ordered:
            if v not in visible:
                continue
            p = float(transform.transform(np.array([v]))[0])
            if all(abs(p-q) >= .16 * (limits[1]-limits[0]) for q in positions):
                ticks.append(v)
                positions.append(p)
        ax.yaxis.set_major_locator(FixedLocator(sorted(ticks)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(METRICS[metric])
    else:
        span = max(hi-lo, .02 if metric != "rmse_cm_s" else 1.)
        bottom, top = lo-.08*span, hi+.08*span
        if metric == "pearson_r":
            bottom, top = max(-1., bottom), min(1., top)
        elif metric == "r2":
            top = min(1., top)
        elif metric == "rmse_cm_s":
            bottom = max(0., bottom)
        ax.set_ylim(bottom, top)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
        ax.set_ylabel(METRICS[metric])
    if metric in ("r2", "pearson_r") and ax.get_ylim()[0] <= 0 <= ax.get_ylim()[1]:
        ax.axhline(0, color="#a7b2b2", lw=.65, ls=":", zorder=1)


def plot(summary, frequency, stem, out):
    subset = summary[summary.frequency_hz.eq(frequency)]
    models = [m for m in POTENTIAL if m in set(subset.model)]
    data = subset[subset.model.isin(models) & subset.metric.isin(
        [m+"_mean" for m in METRICS])].copy()
    if data.duplicated(["model", "query_data", "metric", "k"]).any():
        raise ValueError("Ambiguous calibration comparison; resolve aggregation/context first")
    scale_data = summary[summary.model.isin(POTENTIAL) & summary.metric.isin(
        [m+"_mean" for m in METRICS])]
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.65), facecolor="white", sharey="col", sharex=True)
    fig.subplots_adjust(left=.105, right=.975, bottom=.135, top=.80, hspace=.42, wspace=.52)
    fig.legend(handles=[marker_line(m, label=True) for m in models],
               loc="upper center", bbox_to_anchor=(.5,.985), ncol=4,
               frameon=False, fontsize=9, handlelength=2.0,
               labelspacing=.5, columnspacing=1.25)
    for i, (variant, row_label) in enumerate(zip(INPUTS, ROW_LABELS)):
        row = axes[i]
        fig.text(.54, row[0].get_position().y1+.026, row_label,
                 ha="center", fontsize=10)
        for j, (metric, label) in enumerate(METRICS.items()):
            ax = row[j]
            points = data[data.query_data.eq(variant) & data.metric.eq(metric+"_mean")]
            for model in models:
                _, color, marker, style = STYLE[model]
                series = points[points.model.eq(model)].set_index("k").reindex(KS)
                valid = series.value.notna()
                ci = valid & series.ci_low.notna() & series.ci_high.notna()
                ax.vlines(series.index[ci], series.loc[ci,"ci_low"],
                          series.loc[ci,"ci_high"], color=color, alpha=.65, lw=.85, zorder=2)
                # Keep missing correlations as NaN: no connecting line across them.
                ax.plot(series.index, series.value, color=color, marker=marker,
                        linestyle=style, lw=1.3,
                        markersize=5.8 if model=="eegnet" else 4.1,
                        markerfacecolor="none" if model=="eegnet" else color,
                        markeredgewidth=.95 if model=="eegnet" else .6,
                        zorder=4 if model=="eegnet" else 3)
            set_metric_axis(ax, scale_data[scale_data.metric.eq(metric+"_mean")], metric)
            ax.tick_params(labelleft=True, labelbottom=(i==1))
            ax.spines[["top","right"]].set_visible(False)
            for side in ("left","bottom"):
                ax.spines[side].set_color("#556368")
                ax.spines[side].set_linewidth(.65)
            ax.grid(axis="y", color="#e4e9e8", lw=.55)
            ax.set_axisbelow(True)
            ax.set_xticks(KS)
            ax.set_xlim(-.8, 20.8)
            ax.tick_params(length=3, width=.65, pad=3)
            ax.text(-.07, 1.025, chr(ord("A")+3*i+j), transform=ax.transAxes,
                    fontsize=11, weight="bold", ha="left")
    fig.supxlabel(r"Number of labeled calibration trials, $k$", y=.035, fontsize=10)
    for ext in ("pdf", "svg", "png"):
        metadata = ({"CreationDate":None, "ModDate":None} if ext=="pdf" else
                    {"Date":None} if ext=="svg" else None)
        fig.savefig(out/f"{stem}.{ext}", dpi=600, facecolor="white",
                    bbox_inches="tight", pad_inches=.08, metadata=metadata)
    # The same metric has identical bounds and ticks in every panel and frequency.
    for j in range(3):
        assert np.allclose(axes[0,j].get_ylim(), axes[1,j].get_ylim())
        assert np.array_equal(axes[0,j].get_yticks(), axes[1,j].get_yticks())
    plt.close(fig)
    # Keep evaluation provenance in the source table, not in plot labels.
    data.to_csv(out/f"{stem}_source.csv", index=False)


def read_lora_metrics(directory):
    directory = Path(directory)
    tables = []
    for arm in ("recorded", "amp10"):
        path = directory / f"task4_4_metrics_{arm}_summary.csv"
        d = pd.read_csv(path, dtype={"frequency_hz": str})
        if set(d.arm) != {arm} or set(d["mask"]) != {"native"}:
            raise ValueError(f"Unexpected arm or mask: {path}")
        query = d[d.split.eq("query")]
        expected = {(method, freq, k, field)
                    for method in ("eegnet_lora", "eegnet_lora_ensemble")
                    for freq in ("pooled", "3", "20") for k in KS for field in FIELDS}
        keys = ["method", "frequency_hz", "k", "metric"]
        if query.duplicated(keys).any() or set(query[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete or ambiguous LoRA metrics: {path}")
        tables.append(d)
    return pd.concat(tables, ignore_index=True)



def combine_lora(summary, lora):
    new = lora[lora.split.eq("query") & lora.method.eq("eegnet_lora_ensemble")].copy()
    new["model"] = new.method
    new["query_data"] = new.arm.map({"recorded": INPUTS[0], "amp10": INPUTS[1]})
    new["frequency_hz"] = new.frequency_hz.map({"pooled": "pooled", "3": 3, "20": 20})
    return pd.concat([summary, new], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=HERE / "source_data")
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    parser.add_argument("--include-lora", action="store_true", help="Include EEGNet-LoRA in the principal plots")
    parser.add_argument("--lora-root", type=Path)
    parser.add_argument("--lora-ref", default="origin/eegnet-lora", help=argparse.SUPPRESS)
    parser.add_argument("--lora-metrics-dir", type=Path)
    args = parser.parse_args()
    path = args.source_dir / "matched_per_draw.csv"
    if not path.is_file():
        parser.error(f"Missing original figure data: {path}")
    _, summary = summarize(pd.read_csv(path))
    metrics_dir = args.lora_metrics_dir
    if args.include_lora and metrics_dir is None:
        root = (args.lora_root or HERE.parent) / "task4_results"
        candidates = (root / "archived_only", root)
        metrics_dir = next((p for p in candidates if all(
            (p/f"task4_4_metrics_{arm}_summary.csv").is_file()
            for arm in ("recorded", "amp10"))), None)
        if metrics_dir is None:
            parser.error("Provide --lora-metrics-dir containing both LoRA metric summaries")
    if metrics_dir is not None:
        summary = combine_lora(summary, read_lora_metrics(metrics_dir))
    configure_fonts()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for freq, stem in (("pooled", "figure3"), (3, "figure3_3hz"), (20, "figure3_20hz")):
        plot(summary, freq, stem, out)


if __name__ == "__main__":
    main()
