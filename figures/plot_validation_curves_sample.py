#!/usr/bin/env python3
"""Draw sample OFF validation gain and selected-checkpoint R²."""
import argparse

from matplotlib.ticker import MaxNLocator
from sample_plot_inputs import MODEL_STYLES, add_training_arguments, load_training, plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    args = parser.parse_args()
    history, validation = load_training(args.gru_output, args.mlp_output)

    fig, (curve, endpoint) = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
    models = ("GRU", "MLP · OFF")
    for index, model in enumerate(models):
        rows = history.loc[history.model.eq(model)]
        color, marker = MODEL_STYLES[model]
        curve.plot(rows.epoch, rows.validation_joint_gain, color=color, marker=marker, label=model)
        selected = rows.loc[rows.selected]
        curve.scatter(selected.epoch, selected.validation_joint_gain, s=130, facecolors="none",
                      edgecolors="#263238", linewidths=1, zorder=3)
        r2 = validation.loc[validation.model.eq(model), "r2"].mean()
        endpoint.scatter(index, r2, color=color, marker=marker, s=50, zorder=3)
    curve.set(xlabel="Training epoch", ylabel=r"Validation neural gain ($\Delta R^2$)")
    curve.xaxis.set_major_locator(MaxNLocator(integer=True))
    curve.legend(frameon=False)
    endpoint.set_xticks(range(len(models)), models)
    endpoint.set(ylabel=r"Mean validation-day $R^2$", title="Selected checkpoint", xlim=(-0.5, 1.5))
    for ax in (curve, endpoint):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Sample OFF validation")
    save(fig, args.output_dir, "validation_curves_sample", {
        "validation_curves_sample": history.drop(columns="train_loss"),
        "validation_selected_sample": validation,
    })


if __name__ == "__main__":
    main()
