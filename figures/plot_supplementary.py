#!/usr/bin/env python3
"""Regenerate supplemental/poster plots from saved results; never retrain a model."""
import argparse
import io
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KS = [0, 2, 5, 10, 20]
TRANSFORMERS = {
    "Original Transformer": ("final_in_context", "#526779"),
    "Transformer + ridge": ("calibrated_a0", "#95658e"),
    "Transformer + ridge + jitter": ("improve_jitter", "#00866d"),
}


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def read_lora(path, root=None, ref="origin/eegnet-lora"):
    if root is not None:
        return (Path(root) / path).read_text()
    local = ROOT / path
    if local.is_file():
        return local.read_text()
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{ref}:{path}"],
            text=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise FileNotFoundError(
            f"{path}: fetch the LoRA branch or provide --lora-root / --lora-ref"
        ) from exc


def curve(ax, histories, x, y, color, checkpoint=None):
    series = []
    for frame in histories:
        valid = frame.dropna(subset=[x, y]).sort_values(x)
        if valid.empty:
            continue
        ax.plot(valid[x], valid[y], color=color, alpha=.23, lw=1)
        series.append(valid.set_index(x)[y])
        if checkpoint is not None:
            eligible = frame.dropna(subset=[checkpoint])
            if not eligible.empty:
                best = eligible.loc[eligible[checkpoint].idxmax()]
                if pd.notna(best[y]):
                    ax.scatter(best[x], best[y], facecolor="white", edgecolor=color,
                               s=25, zorder=5)
    if series:
        table = pd.concat(series, axis=1)
        # Only call a curve the all-run mean where every included run is present.
        avg = table.mean(axis=1).where(table.count(axis=1) == len(series))
        ax.plot(avg.index, avg, color=color, lw=2)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)


def transformer_figures(out):
    histories = {}
    timing = []
    for label, (prefix, color) in TRANSFORMERS.items():
        histories[label] = []
        for seed in range(1, 6):
            path = ROOT / "data/task5_runs" / f"{prefix}_seed{seed}" / "history.csv"
            frame = pd.read_csv(path)
            histories[label].append(frame)
            last = frame.sort_values("step").iloc[-1]
            timing.append(dict(model=label, seed=seed, steps=int(last.step),
                               minutes=float(last.minutes), source=str(path.relative_to(ROOT))))
    times = pd.DataFrame(timing)
    times.to_csv(out / "transformer_training_cost_per_seed.csv", index=False)
    times.groupby("model", sort=False).minutes.agg(
        ["count", "mean", "std", "min", "max", "sum"]
    ).to_csv(out / "transformer_training_cost_summary.csv")

    for metrics, name in [
        (["train_loss"], "transformer_training_mse"),
        (["holdout_loss", "val_r2"], "transformer_validation_curves"),
        (["train_loss", "holdout_loss", "val_r2"], "transformer_optimization_combined"),
    ]:
        fig, axes = plt.subplots(len(metrics), 3, figsize=(10, 2.6 * len(metrics)),
                                 squeeze=False, layout="constrained")
        for j, (label, (_, color)) in enumerate(TRANSFORMERS.items()):
            for i, metric in enumerate(metrics):
                ax = axes[i, j]
                curve(ax, histories[label], "step", metric, color, "val_r2")
                ax.set_title(label if i == 0 else "")
                ax.set_xlabel("Training iteration")
                ax.set_ylabel({"train_loss": "Training masked MSE",
                               "holdout_loss": "Held-out masked MSE",
                               "val_r2": "Validation R²"}[metric])
        save(fig, out, name)

    fig, axes = plt.subplots(3, 2, figsize=(9, 8), layout="constrained")
    validation = pd.read_csv(ROOT / "task5_results/improve_comparison_val.csv")
    for i, (label, (_, color)) in enumerate(TRANSFORMERS.items()):
        for j, metric in enumerate(("train_loss", "val_r2")):
            curve(axes[i, j], histories[label], "step", metric, color, "val_r2")
            axes[i, j].set_title(label)
            axes[i, j].set_xlabel("Training iteration")
            axes[i, j].set_ylabel("Masked MSE" if j == 0 else "Validation R²")
        sub, aa = plt.subplots(1, 3, figsize=(10, 2.8), layout="constrained")
        for ax, metric in zip(aa, ("train_loss", "holdout_loss", "val_r2")):
            curve(ax, histories[label], "step", metric, color, "val_r2")
            ax.set_xlabel("Training iteration")
            ax.set_ylabel({"train_loss": "Training MSE", "holdout_loss": "Held-out MSE",
                           "val_r2": "Validation R²"}[metric])
        sub.suptitle(label)
        save(sub, out, f"curves_{TRANSFORMERS[label][0]}")
    save(fig, out, "transformer_training_and_validation")

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), layout="constrained")
    for ax, (label, (_, color)), field in zip(
            axes, TRANSFORMERS.items(),
            ("first_model", "calibrated_one_model", "final_one_model")):
        for arm, marker in (("recorded", "o"), ("amp10", "s")):
            d = validation[validation.input.eq(arm)].sort_values("k")
            ax.plot(d.k, d[field], marker=marker, label=arm, color=color,
                    linestyle="-" if arm == "recorded" else "--")
        ax.set_title(label)
        ax.set_xlabel("Calibration trials, k")
        ax.set_ylabel("Validation R² (mean of seed scores)")
        ax.legend(frameon=False)
    save(fig, out, "transformer_validation_vs_k")
    return times


def baseline_histories(out, extra_history=None):
    # These are the actual committed histories, not the newer uncommitted
    # five-seed multitask runs. The archive GRU has 64 hidden units.
    runs = []
    gru_paths = sorted((ROOT / "task3_results/gru/training").glob("*_training.csv"))
    for p in gru_paths:
        d = pd.read_csv(p)
        if {"epoch", "train_loss", "val_gain_joint"} <= set(d):
            runs.append(("GRU " + p.stem.split("_seed")[0].split("_h")[-1] +
                         " units (archived single run)", [d], "val_gain_joint",
                         "Validation neural gain", "#526779"))
    p = ROOT / "task4_results/MLP/off/training.csv"
    if p.exists():
        runs.append(("MLP OFF (archived single run)", [pd.read_csv(p)],
                     "val_neural_gain", "Validation neural gain", "#a45d43"))
    for prefix, label, color in [
        ("eegnet_seed", "EEGNet OFF", "#526779"),
        ("eegnet_synthetic_frequencies_seed", "EEGNet + sine", "#00866d"),
    ]:
        frames = []
        for p in sorted((ROOT / "task4/training_logs").glob(prefix + "*.json")):
            frames.append(pd.DataFrame(json.loads(p.read_text())["training_log"]))
        if frames:
            runs.append((label, frames, "val_r2", "Validation R²", color))
    committed_count = len(runs)
    if extra_history:
        # Explicit manifest prevents accidental mixing of different architectures.
        # Paths are relative to the manifest; each entry is one configuration.
        manifest = Path(extra_history)
        for entry in json.loads(manifest.read_text()):
            frames = [pd.read_csv(manifest.parent / p) for p in entry["files"]]
            runs.append((entry["label"], frames, entry["validation_column"],
                         entry["validation_label"], entry.get("color", "#526779")))
    if not runs:
        raise FileNotFoundError("No baseline training histories")
    fig, axes = plt.subplots(len(runs), 2, figsize=(8, 2.6 * len(runs)),
                             squeeze=False, layout="constrained")
    for i, (label, frames, metric, val_label, color) in enumerate(runs):
        loss_label = "Training MSE (cm/s)²" if label.startswith("EEGNet") else "Training multitask loss"
        single, sa = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
        for pair in (axes[i], sa):
            for ax, y, ylabel in zip(pair, ("train_loss", metric), (loss_label, val_label)):
                # Checkpoint rules for the committed EEGNet and MLP are in their
                # training code; GRU uses joint gain. Don't infer selected epochs
                # from extra histories when the stopping rule is not specified.
                checkpoint = metric if i < committed_count else None
                curve(ax, frames, "epoch", y, color, checkpoint)
                ax.set_title(label)
                ax.set_xlabel("Epoch")
                ax.set_ylabel(ylabel)
        slug = "".join(c.lower() if c.isalnum() else "_" for c in label).strip("_")
        save(single, out, "baseline_curves_" + slug)
    save(fig, out, "baseline_training_validation_combined")
    for metric_type in ("train", "validation"):
        fig, axes = plt.subplots(int(np.ceil(len(runs)/3)), 3, figsize=(10, 2.6*int(np.ceil(len(runs)/3))), squeeze=False, layout="constrained")
        for i, ax in enumerate(axes.flat):
            if i >= len(runs):
                ax.axis("off")
                continue
            label, frames, metric, val_label, color = runs[i]
            y = "train_loss" if metric_type == "train" else metric
            ylabel = ("Training MSE (cm/s)²" if label.startswith("EEGNet") else "Training multitask loss") if metric_type == "train" else val_label
            curve(ax, frames, "epoch", y, color, metric if i < committed_count else None)
            ax.set(title=label, xlabel="Epoch", ylabel=ylabel)
        save(fig, out, "baseline_" + metric_type + "_curves")


def lora_figures(out, root=None, ref="origin/eegnet-lora"):
    scores = []
    for arm, suffix in (("Recorded stimulation", ""), ("10× artifact", "_amp10")):
        path = f"task4_results/task4_4{suffix}_summary.csv"
        d = pd.read_csv(io.StringIO(read_lora(path, root, ref)))
        d["arm"] = arm
        if set(d.k) != set(KS) or set(d.method) != {"eegnet_lora", "eegnet_lora_ensemble"}:
            raise ValueError(f"Incomplete or unexpected LoRA summary: {path}")
        scores.append(d)
    scores = pd.concat(scores, ignore_index=True)
    scores.to_csv(out / "eegnet_lora_calibration_source.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    for ax, (arm, d) in zip(axes, scores.groupby("arm", sort=False)):
        for method, label, color in [
            ("eegnet_lora", "Mean individual model", "#526779"),
            ("eegnet_lora_ensemble", "Five-seed ensemble", "#00866d"),
        ]:
            g = d[d.method.eq(method)].sort_values("k")
            ax.errorbar(g.k, g.r2, yerr=[g.r2-g.ci_low, g.ci_high-g.r2],
                        marker="o", color=color, capsize=2, label=label)
        ax.axhline(0, color="gray", ls=":", lw=1)
        ax.set_title(arm)
        ax.set_xlabel("Calibration trials, k")
        ax.set_ylabel("Query R²")
        ax.set_xticks(KS)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("EEGNet–LoRA (k=0: unadapted EEGNet)")
    save(fig, out, "figure3_eegnet_lora")

    selection = pd.read_csv(io.StringIO(read_lora(
        "task4_results/task4_4_lora_selection_summary.csv", root, ref)))
    fig, ax = plt.subplots(figsize=(5, 3.3), layout="constrained")
    for rank, d in selection.groupby("rank"):
        d = d.sort_values("epochs")
        ax.plot(d.epochs, d.r2_mean_over_k, marker="o", label=f"Rank {rank}")
    choice = json.loads(read_lora("task4_results/task4_4_lora_choice.json", root, ref))
    best = selection[selection["rank"].eq(choice["rank"]) & selection.epochs.eq(choice["epochs"])]
    ax.scatter(best.epochs, best.r2_mean_over_k, marker="*", s=100, color="black",
               label="Selected")
    ax.set(xlabel="Adaptation epochs", ylabel="Selection-session query R²",
           title="LoRA rank/epoch selection (training split)")
    ax.legend(frameon=False)
    save(fig, out, "eegnet_lora_selection")

    fig, axes = plt.subplots(2, 4, figsize=(11, 5), layout="constrained", sharex=True)
    for i, (arm, suffix) in enumerate((("Recorded", ""), ("10× artifact", "_amp10"))):
        p = f"task4/training_logs/eegnet_lora{suffix}_test.jsonl"
        rows = [json.loads(line) for line in read_lora(p, root, ref).splitlines() if line.strip()]
        table = pd.DataFrame(rows)
        keys = ["session", "k", "draw", "seed"]
        if table.duplicated(keys).any():
            raise ValueError(f"Duplicate LoRA loss histories: {p}")
        for j, k in enumerate(KS[1:]):
            subset = table[table.k.eq(k)]
            if subset.empty:
                raise ValueError(f"Missing LoRA loss histories at k={k}: {p}")
            records = []
            for row in subset.itertuples():
                for epoch, loss in enumerate(row.train_loss, 1):
                    records.append((row.session, epoch, loss))
            per_session = pd.DataFrame(records, columns=["session", "epoch", "loss"]
                                       ).groupby(["session", "epoch"]).loss.mean().unstack(0)
            ax = axes[i, j]
            ax.plot(per_session.index, per_session, color="#526779", alpha=.15, lw=.6)
            ax.plot(per_session.index, per_session.mean(axis=1), color="#00866d", lw=2)
            ax.set_title(f"{arm}, k={k}")
            ax.set_xlabel("Adaptation epoch")
            if j == 0:
                ax.set_ylabel("Calibration training loss")
    fig.suptitle("EEGNet–LoRA adaptation loss (test calibration trials only)")
    save(fig, out, "eegnet_lora_adaptation_loss")
    return scores


def cost_figures(out, times, lora_scores=None):
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for i, (model, g) in enumerate(times.groupby("model", sort=False)):
        ax.scatter(np.full(len(g), i), g.minutes, color="#526779", alpha=.55)
        ax.scatter(i, g.minutes.mean(), marker="D", color="#00866d", zorder=3)
    ax.set_xticks(range(len(TRANSFORMERS)), list(TRANSFORMERS), rotation=12, ha="right")
    ax.set_ylabel("Elapsed minutes per 6,000-step run")
    ax.set_title("Recorded transformer training cost (includes evaluation)")
    save(fig, out, "transformer_training_cost")

    # Analytic counts: trainable scalars in exact committed model definitions.
    # Do not use the 256-unit sweep GRU count for the distinct matched GRU.
    encoder = 16*125 + 2*16 + 32*35 + 2*32 + 32*64 + 64*32 + 2*64 + (99+1)*128
    layer = 4*128**2 + 4*128 + 2*128*512 + 512+128 + 4*128
    original = encoder + 4*layer + 40*128 + 21*128 + 3*128 + 4*128 + 2*128 + 129*2
    calibrated = encoder + 4*layer + 40*128 + 2*128 + 129*32 + 2*32 + 32*2 + 40*2 + 2
    archived_gru = (315+1)*48 + 3*64*(48+64+2) + 4*(64+1)
    archived_mlp = (315+1)*48+(960+1)*64+4*65
    counts = [
        ("Original Transformer", original, original, "task5_model.py; 128 width, 4 layers"),
        ("Transformer + ridge", calibrated, calibrated, "task5_calibrated.py"),
        ("Transformer + ridge + jitter", calibrated, calibrated, "task5_improve.py; jitter only"),
        ("EEGNet", 5922, 5922, "manuscript architecture; CausalEEGNet in task4 notebook"),
        ("EEGNet LoRA rank 8 (unmerged)", 5922+4464, 4464, "analytic: rank*(in*kernel+out) over three ungrouped convs"),
        ("GRU sweep 256 units", 413698, 413698, "task4_results/gru_sweep.csv; not matched multitask GRU"),
        ("MLP notebook", 90194, 90194, "2800->32->16->2; not matched multitask MLP"),
        ("Multitask MLP", archived_mlp, archived_mlp, "task4/MLP/task4_mlp_train.py CONFIG"),
        ("Archived multitask GRU, 64 units", archived_gru, archived_gru,
         "task3_gru_core.py; 315 inputs, projection 48, hidden 64, four outputs"),
    ]
    pd.DataFrame(counts, columns=["model", "total_parameters", "trainable_parameters_during_optimization",
                                "source_or_assumption"]).to_csv(out / "parameter_counts.csv", index=False)

    # Use only identical model versions in the accuracy/cost plot; no substitution
    # of the notebook architecture counts for the archived multitask baselines.
    test = pd.read_csv(ROOT / "task5_results/improve_test_r2.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, arm in zip(axes, ("recorded", "amp10")):
        d = test[(test.input.eq(arm)) & (test.k.eq(20))].iloc[0]
        for label, x, y, marker, color in [
            ("Original", original, d.first_model, "o", "#526779"),
            ("+ ridge", calibrated, d.calibrated, "s", "#95658e"),
            ("+ ridge + jitter", calibrated, d.final, "^", "#00866d"),
        ]:
            ax.scatter(x, y, marker=marker, color=color, label=label)
        if lora_scores is not None:
            arm_label = "Recorded stimulation" if arm == "recorded" else "10× artifact"
            row = lora_scores[(lora_scores.arm.eq(arm_label)) & lora_scores.k.eq(20)
                              & lora_scores.method.eq("eegnet_lora")].iloc[0]
            ax.scatter(5922+4464, row.r2, marker="D", color="#a45d43", label="EEGNet–LoRA")
        ax.set_xscale("log")
        ax.set_xlabel("Parameters per model (unmerged LoRA)")
        ax.set_ylabel("Saved test R² (mean individual scores)")
        ax.set_title(arm)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Descriptive accuracy–size comparison; source-specific query masks")
    save(fig, out, "accuracy_vs_parameters")



def saved_r2_comparison(out, lora_scores=None):
    """Descriptive R² from committed tables, not a common-mask comparison."""
    baseline = pd.read_csv(ROOT / "task4_results/MLP/matched_adaptation/test/aggregate.csv")
    original = pd.read_csv(ROOT / "task5_results/summary_test.csv")
    final = pd.read_csv(ROOT / "task5_results/improve_test_r2.csv")
    rows = []
    for arm, variant in (("recorded", "recorded_on"), ("amp10", "parrm_amp10")):
        for model, label in (("gru_off_seed1", "GRU archived seed 1"),
                             ("mlp_off", "MLP archived OFF")):
            d = baseline[(baseline.model.eq(model)) & baseline.query_data.eq(variant) &
                         (baseline.context_source.eq("on") | baseline.k.eq(0))]
            for r in d.itertuples():
                rows.append((arm, label, r.k, r.r2, "matched_adaptation/test/aggregate.csv"))
        d = original[original.input.eq(arm)]
        for method, label in (("in_context", "Original Transformer (seed mean)"),
                              ("labels_only", "Transformer labels-only")):
            for r in d[d.method.eq(method)].itertuples():
                rows.append((arm, label, r.k, r.r2, "summary_test.csv"))
        for r in final[final.input.eq(arm)].itertuples():
            rows.append((arm, "Transformer + ridge + jitter (ensemble)", r.k,
                         r.final_average, "improve_test_r2.csv"))
        if lora_scores is not None:
            label = "Recorded stimulation" if arm == "recorded" else "10× artifact"
            for r in lora_scores[(lora_scores.arm.eq(label)) &
                                 lora_scores.method.eq("eegnet_lora_ensemble")].itertuples():
                rows.append((arm, "EEGNet LoRA (ensemble)", r.k, r.r2,
                             "task4_4 summary CSV"))
    data = pd.DataFrame(rows, columns=["input", "model", "k", "r2", "source"])
    if data.duplicated(["input", "model", "k"]).any():
        raise ValueError("Ambiguous saved R² rows")
    data.to_csv(out / "saved_r2_comparison_source.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, arm in zip(axes, ("recorded", "amp10")):
        for model, d in data[data.input.eq(arm)].groupby("model", sort=False):
            d = d.sort_values("k")
            ax.plot(d.k, d.r2, marker="o", label=model)
        ax.set_yscale("symlog", linthresh=.15)
        ax.axhline(0, color="gray", ls=":", lw=.8)
        ax.set(title=arm, xlabel="Calibration trials, k", ylabel="Saved query R²")
        ax.set_xticks(KS)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Archived/native results: different masks, draws and aggregation")
    save(fig, out, "saved_r2_comparison")


def full_metric_figures(out, metrics_dir, source_dir):
    from plot_figure3 import read_lora_metrics, plot_lora_metrics, summarize as summarize_models
    from plot_figure5 import summarize as summarize_transformers

    lora = read_lora_metrics(metrics_dir)
    plot_lora_metrics(pd.DataFrame(), lora, out, native_only=True)
    matched = source_dir / "matched_per_draw.csv"
    if matched.is_file():
        _, summary = summarize_models(pd.read_csv(matched, float_precision="round_trip"))
        plot_lora_metrics(summary, lora, out)
    else:
        print(f"Skipped all-model r/RMSE comparison: missing {matched}")

    ablation = source_dir / "figure5_curve_per_seed.csv"
    if not ablation.is_file():
        print(f"Skipped full accuracy/parameter comparison: missing {ablation}")
        return
    _, transformer, _ = summarize_transformers(pd.read_csv(ablation, float_precision="round_trip"))
    parameter_table = pd.read_csv(out / "parameter_counts.csv").set_index("model")
    labels = {"original": "Original Transformer", "calibrated": "Transformer + ridge",
              "final": "Transformer + ridge + jitter"}
    rows = []
    for arm, variant in (("recorded", "recorded_on"), ("amp10", "parrm_amp10")):
        t = transformer[transformer.query_data.eq(variant) & transformer.k.eq(20) &
                        transformer.metric.isin(["r2_mean", "pearson_r_mean", "rmse_cm_s_mean"])]
        for row in t.itertuples():
            label = labels[row.series]
            rows.append(dict(arm=arm, model=label, metric=row.metric,
                             value=row.value, ci_low=row.ci_low, ci_high=row.ci_high,
                             parameters=parameter_table.loc[label, "total_parameters"], mask="common"))
        d = lora[lora.arm.eq(arm) & lora.method.eq("eegnet_lora") & lora.split.eq("query") &
                 lora.frequency_hz.eq("pooled") & lora.k.eq(20) &
                 lora.metric.isin(["r2_mean", "pearson_r_mean", "rmse_cm_s_mean"])]
        for row in d.itertuples():
            label = "EEGNet LoRA rank 8 (unmerged)"
            rows.append(dict(arm=arm, model=label, metric=row.metric,
                             value=row.value, ci_low=row.ci_low, ci_high=row.ci_high,
                             parameters=parameter_table.loc[label, "total_parameters"], mask="native"))
    data = pd.DataFrame(rows)
    data.to_csv(out / "accuracy_vs_parameters_metrics_source.csv", index=False)
    metrics = {"r2_mean": "R²", "pearson_r_mean": "Pearson r", "rmse_cm_s_mean": "RMSE (cm/s)"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.3), layout="constrained")
    for i, arm in enumerate(("recorded", "amp10")):
        for j, (metric, ylabel) in enumerate(metrics.items()):
            ax = axes[i,j]
            d = data[data.arm.eq(arm) & data.metric.eq(metric)]
            for index, row in enumerate(d.itertuples()):
                marker = "D" if row.mask == "native" else ("o", "s", "^")[index % 3]
                color = "#a45d43" if row.mask == "native" else TRANSFORMERS[row.model][1]
                ax.scatter(row.parameters, row.value, marker=marker, color=color, label=row.model)
                ax.vlines(row.parameters, row.ci_low, row.ci_high, color=color, lw=.9)
            ax.set_xscale("log")
            ax.set(title="Recorded stimulation" if arm == "recorded" else "10× artifact",
                   xlabel="Parameters per model", ylabel=ylabel)
            ax.grid(axis="y", alpha=.2)
    axes[0,0].legend(frameon=False, fontsize=7)
    fig.suptitle("Accuracy–size, k=20, mean individual scores; common vs native masks")
    save(fig, out, "accuracy_vs_parameters_metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"figures"/"supplementary")
    parser.add_argument("--lora-root", type=Path)
    parser.add_argument("--lora-ref", default="origin/eegnet-lora")
    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--extra-history", type=Path)
    parser.add_argument("--lora-metrics-dir", type=Path)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"figures"/"source_data")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    times = transformer_figures(out)
    baseline_histories(out, args.extra_history)
    lora = None if args.skip_lora else lora_figures(out, args.lora_root, args.lora_ref)
    cost_figures(out, times, lora)
    saved_r2_comparison(out, lora)
    metrics_dir = args.lora_metrics_dir
    if metrics_dir is None and not args.skip_lora:
        candidate = (args.lora_root or ROOT) / "task4_results"
        if all((candidate / f"task4_4_metrics_{arm}_summary.csv").is_file()
               for arm in ("recorded", "amp10")):
            metrics_dir = candidate
    if metrics_dir is not None and not args.skip_lora:
        full_metric_figures(out, metrics_dir, args.source_dir)


if __name__ == "__main__":
    main()
