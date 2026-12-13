#!/usr/bin/env python3
"""Draw the sample OFF training histories for GRU and MLP."""
import argparse

from matplotlib.ticker import MaxNLocator
from sample_plot_inputs import MODEL_STYLES, add_training_arguments, load_training, plt, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    args = parser.parse_args()
    history, _ = load_training(args.gru_output, args.mlp_output)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.0, 3.2), layout="constrained")
    for ax, model in zip(axes, ("GRU", "MLP · OFF")):
        rows = history.loc[history.model.eq(model)]
        color, marker = MODEL_STYLES[model]
        ax.plot(rows.epoch, rows.train_loss, color=color, marker=marker)
        selected = rows.loc[rows.selected]
        ax.scatter(selected.epoch, selected.train_loss, s=130, facecolors="none",
                   edgecolors="#263238", linewidths=1, label="Selected epoch", zorder=3)
        ax.set(title=model, xlabel="Training epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Multitask training loss")
    axes[1].legend(frameon=False)
    fig.suptitle("Sample OFF training")
    save(fig, args.output_dir, "training_curves_sample", {"training_curves_sample": history})


if __name__ == "__main__":
    main()
