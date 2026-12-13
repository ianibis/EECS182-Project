#!/usr/bin/env python3
"""Compare GRU and MLP sample evaluations with 20 same-day OFF trials."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sample_plot_inputs import MODEL_STYLES, plt, read_csv, save


KEY = ["split", "session", "dataset", "condition", "off_reference"]
SCORES = {"r2": r"$R^2$", "gain_over_adapted_time": r"Gain over adapted time ($\Delta R^2$)"}
DATASET = {"off": "OFF", "on_1x": "Recorded ON", "on_10x": "10× artifact", "on_parrm": "PARRM-cleaned ON"}
CONDITION = {"no_stim": "", "am3hz": " · 3 Hz", "am20hz": " · 20 Hz"}
MLP_RUNS = {"off": "MLP · OFF", "on_1x": "MLP · recorded ON", "on_10x": "MLP · 10× ON"}


def load_scores(gru_path, mlp_path, split):
    columns = [*KEY, "n_bins", *SCORES]
    gru = read_csv(gru_path, columns)
    mlp = read_csv(mlp_path, [*columns, "run"])
    if {"method", "time_correction"} & set(mlp.columns):
        if not {"method", "time_correction"} <= set(mlp.columns):
            raise ValueError(f"{mlp_path}: incomplete calibration-ablation columns")
        mlp = mlp.loc[mlp.method.eq("full") & mlp.time_correction.eq("on")]
    if not gru.split.eq(split).all() or not mlp.split.eq(split).all():
        raise ValueError(f"Expected {split} output for both models")
    if mlp.empty or set(mlp.run) - set(MLP_RUNS):
        raise ValueError(f"{mlp_path}: expected scores for recognized MLP training runs")
    if (set(gru.dataset) - set(DATASET) or set(gru.condition) - set(CONDITION) or
            not np.isfinite(gru[["n_bins", *SCORES]].to_numpy()).all() or gru.n_bins.le(0).any()):
        raise ValueError(f"{gru_path}: unrecognized conditions or invalid GRU scores")

    order = {dataset: index for index, dataset in enumerate(DATASET)}
    gru = gru[columns].assign(dataset_order=gru.dataset.map(order))
    gru = gru.sort_values(["off_reference", "session", "dataset_order"]).drop(columns="dataset_order")
    reference = gru.set_index(KEY)
    output = [gru.assign(model="GRU ensemble", run="ensemble")]
    if not reference.index.is_unique:
        raise ValueError(f"{gru_path}: duplicate session/dataset scores")
    for run, label in MLP_RUNS.items():
        rows = mlp.loc[mlp.run.eq(run), columns].set_index(KEY)
        if rows.empty:
            continue
        if not rows.index.is_unique or set(rows.index) != set(reference.index):
            raise ValueError(f"{mlp_path}: {run} rows do not match the GRU session/dataset keys")
        rows = rows.reindex(reference.index)
        if (not rows.n_bins.eq(reference.n_bins).all()
                or not np.isfinite(rows[list(SCORES)].to_numpy()).all()):
            raise ValueError(f"{mlp_path}: {run} has invalid scores or different scored-bin counts")
        output.append(rows.reset_index().assign(model=label, run=run))
    return pd.concat(output, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--gru-output", type=Path, required=True, help="GRU sample evaluation output directory")
    parser.add_argument("--mlp-output", type=Path, required=True,
                        help="MLP sample evaluation output directory, or its sessions.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh directory for plots and plotted data")
    args = parser.parse_args()
    folder = "validation" if args.split == "val" else "test"
    mlp_path = args.mlp_output if args.mlp_output.is_file() else args.mlp_output / folder / "sessions.csv"
    data = load_scores(args.gru_output / "sessions.csv", mlp_path, args.split)
    models = list(data.model.unique())
    reference = data.loc[data.model.eq(models[0])]
    labels = [f"{row.session.removeprefix('Butters-')} · {DATASET[row.dataset]}{CONDITION[row.condition]}"
              for row in reference.itertuples()]
    y = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.8, max(3.0, 1.9 + len(y) * 0.45)),
                             layout="constrained")
    for ax, (metric, title) in zip(axes, SCORES.items()):
        for model, offset in zip(models, np.linspace(-0.24, 0.24, len(models))):
            color, marker = MODEL_STYLES[model]
            ax.scatter(data.loc[data.model.eq(model), metric], y + offset,
                       label=model, color=color, marker=marker, s=34, zorder=3)
        ax.axvline(0, color="#A7B2B2", linestyle=":", linewidth=1)
        ax.grid(axis="y", color="#E2E8E7")
        ax.set(xlabel=title, ylim=(len(labels) - 0.55, -0.55))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, labels)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"Sample {folder} · 20 same-day OFF calibration trials")
    save(fig, args.output_dir, f"figure3_sample_{folder}", {"figure3_sample_scores": data})


if __name__ == "__main__":
    main()
