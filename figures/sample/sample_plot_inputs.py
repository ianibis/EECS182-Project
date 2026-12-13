"""Read the GRU and MLP sample histories and save figures to a fresh directory."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_STYLES = {
    "GRU ensemble": ("#0072B2", "^"),
    "GRU": ("#0072B2", "^"),
    "MLP · OFF": ("#D55E00", "s"),
    "MLP · recorded ON": ("#00846A", "o"),
    "MLP · 10× ON": ("#82529C", "D"),
}


def read_csv(path, required):
    frame = pd.read_csv(path)
    missing = set(required) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"{path}: expected nonempty CSV with columns {sorted(required)}; missing {sorted(missing)}")
    return frame


def read_history(path, gain_column):
    frame = read_csv(path, ["epoch", "train_loss", gain_column])
    # The GRU writes an epoch-zero baseline without a training loss.
    frame = frame.loc[frame.epoch.ne(0), ["epoch", "train_loss", gain_column]]
    frame = frame.rename(columns={gain_column: "validation_joint_gain"})
    if (frame.empty or not np.array_equal(frame.epoch, np.arange(1, len(frame) + 1))
            or not np.isfinite(frame.to_numpy()).all() or frame.train_loss.lt(0).any()):
        raise ValueError(f"{path}: expected consecutive, finite training epochs")
    return frame


def load_training(gru_output, mlp_output):
    paths = sorted(gru_output.glob("*_training.csv"))
    if len(paths) != 1:
        raise ValueError(f"{gru_output}: expected exactly one GRU *_training.csv")
    gru_path = paths[0]
    prefix = gru_path.name.removesuffix("_training.csv")
    gru_best = json.loads((gru_output / f"{prefix}_summary.json").read_text())["best_epoch"]
    gru = read_history(gru_path, "val_gain_joint")

    mlp_path = mlp_output / "off" / "training.csv"
    mlp = read_history(mlp_path, "val_neural_gain")
    # Mirror the MLP trainer's strict minimum improvement, including early stopping.
    best_gain = -np.inf
    for row in mlp.itertuples(index=False):
        if row.validation_joint_gain > best_gain + 0.00005:
            mlp_best, best_gain = row.epoch, row.validation_joint_gain

    histories, validation = [], []
    for history, best, model, sessions_path, gain_column in [
        (gru, gru_best, "GRU", gru_output / f"{prefix}_sessions.csv", "r2_gain"),
        (mlp, mlp_best, "MLP · OFF", mlp_output / "off" / "sessions.csv", "neural_gain"),
    ]:
        history = history.assign(model=model, selected=history.epoch.eq(best))
        selected = history.loc[history.selected, "validation_joint_gain"]
        sessions = read_csv(sessions_path, ["level", "session", "n_bins", "r2", gain_column])
        val = sessions.loc[sessions.level.eq("val_days"), ["session", "n_bins", "r2", gain_column]]
        val = val.rename(columns={gain_column: "validation_joint_gain"})
        if (len(selected) != 1 or val.empty or val.session.duplicated().any()
                or not np.isfinite(val[["n_bins", "r2", "validation_joint_gain"]].to_numpy()).all()
                or not np.isclose(val.validation_joint_gain.mean(), selected.iloc[0], rtol=0, atol=1e-7)):
            raise ValueError(f"{sessions_path}: validation scores differ from the selected epoch")
        histories.append(history)
        validation.append(val.assign(model=model, epoch=best))
    counts = [frame.set_index("session").n_bins.sort_index() for frame in validation]
    if not counts[0].equals(counts[1]):
        raise ValueError("The GRU and MLP validation sessions or scored-bin counts differ")
    return pd.concat(histories, ignore_index=True), pd.concat(validation, ignore_index=True)


def add_training_arguments(parser):
    parser.add_argument("--gru-output", type=Path, required=True, help="GRU sample training directory")
    parser.add_argument("--mlp-output", type=Path, required=True, help="MLP sample training directory containing off/")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh directory for plots and plotted data")


def save(fig, directory, stem, tables):
    directory.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)
