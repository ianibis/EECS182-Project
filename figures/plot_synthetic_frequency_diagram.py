import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task4 import utils

OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
    }
)

SESSION = utils.STIMULATION_OFF_TRAINING_SESSIONS[0]
TRIAL = 0
CHANNEL = 28
SAMPLE_RATE = utils.SAMPLE_RATE_HZ

dataset = utils.load_lfp_dataset(SESSION, None)
clean = dataset["features"][TRIAL, CHANNEL].astype(np.float64)
n_samples = clean.size
seconds_from_go = np.arange(n_samples) / SAMPLE_RATE - 0.5
# add_synthetic_frequencies measures time from trial start, not from the go cue
seconds_from_start = np.arange(n_samples) / SAMPLE_RATE

single_trial = {key: value[TRIAL : TRIAL + 1] for key, value in dataset.items()}
augmented = utils.add_synthetic_frequencies(single_trial, seed=0)["features"][0, CHANNEL].astype(
    np.float64
)
added_sinusoid = augmented - clean

AMPLITUDE_3HZ, GAIN_3HZ, PHASE_3HZ = 1.5, 1.0, 0.0
sinusoid_3hz = AMPLITUDE_3HZ * GAIN_3HZ * np.sin(2 * np.pi * 3.0 * seconds_from_start + PHASE_3HZ)

# replay the seed-0 draws made inside add_synthetic_frequencies, for the annotation
rng = np.random.default_rng(0)
drawn_frequency = float(rng.choice(utils.STIMULATION_FREQ_HZ))
drawn_amplitude = float(rng.uniform(*utils.STIMULATION_FREQ_MAG))
drawn_phase = float(rng.uniform(0, 2 * np.pi))
n_channels = dataset["features"].shape[1]
drawn_gain = float(rng.uniform(0.5, 1.5, size=(n_channels, 1))[CHANNEL, 0])

fig = plt.figure(figsize=(10.0, 7.2))
grid = fig.add_gridspec(
    3,
    2,
    height_ratios=[0.72, 1.0, 1.0],
    left=0.065,
    right=0.975,
    top=0.965,
    bottom=0.075,
    hspace=0.45,
    wspace=0.22,
)

ax = fig.add_subplot(grid[0, :])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.set_title(
    "(a) Synthetic frequency augmentation: one draw per training trial",
    loc="left",
    fontweight="bold",
    pad=4,
)

box_style = dict(
    boxstyle="round,pad=0.0,rounding_size=0.025", linewidth=1.0, facecolor="white"
)
clean_box = FancyBboxPatch((0.015, 0.46), 0.235, 0.36, edgecolor="0.45", **box_style)
frequency_box = FancyBboxPatch((0.305, 0.46), 0.245, 0.36, edgecolor="#d95f02", **box_style)
augmented_box = FancyBboxPatch((0.615, 0.46), 0.285, 0.36, edgecolor="#1f77b4", **box_style)
parameter_box = FancyBboxPatch(
    (0.015, 0.0), 0.885, 0.40, edgecolor="0.65", linestyle="--", **box_style
)
for patch in (clean_box, frequency_box, augmented_box, parameter_box):
    ax.add_patch(patch)

ax.text(0.132, 0.755, "Clean training trial", ha="center", va="center", fontsize=8.5)
ax.text(0.132, 0.645, r"$x_c(t)$", ha="center", va="center", fontsize=12)
ax.text(
    0.132,
    0.525,
    r"$35\times2{,}000$",
    ha="center",
    va="center",
    fontsize=7.5,
    color="0.35",
)

ax.text(
    0.428,
    0.755,
    "Synthetic frequency",
    ha="center",
    va="center",
    fontsize=8.5,
    color="#a04000",
)
ax.text(
    0.428,
    0.635,
    r"$A\,g_c\,\sin(2\pi f t+\phi)$",
    ha="center",
    va="center",
    fontsize=10.5,
    color="#a04000",
)
ax.text(
    0.428,
    0.525,
    r"$f\in\{3,20\}$ Hz",
    ha="center",
    va="center",
    fontsize=7.5,
    color="#a04000",
)

ax.text(0.758, 0.755, "Augmented trial", ha="center", va="center", fontsize=8.5)
ax.text(
    0.758,
    0.635,
    r"$x'_c(t)=x_c(t)+A g_c\sin(2\pi f t+\phi)$",
    ha="center",
    va="center",
    fontsize=10.5,
)
ax.text(
    0.758,
    0.525,
    r"$35\times2{,}000$",
    ha="center",
    va="center",
    fontsize=7.5,
    color="0.35",
)

ax.text(0.272, 0.640, r"$+$", ha="center", va="center", fontsize=18, color="0.25")
ax.text(0.584, 0.640, r"$=$", ha="center", va="center", fontsize=18, color="0.25")

ax.text(
    0.457,
    0.345,
    "Draw per training trial (one frequency per trial)",
    ha="center",
    va="center",
    fontsize=8.0,
    fontweight="bold",
)
ax.text(
    0.250,
    0.255,
    r"$f\sim\mathrm{Uniform}\{3,20\}$ Hz",
    ha="center",
    va="center",
    fontsize=7.7,
)
ax.text(
    0.250,
    0.165,
    r"$A\sim\mathrm{Uniform}(0.5,3.0)$ z",
    ha="center",
    va="center",
    fontsize=7.7,
)
ax.text(
    0.665,
    0.255,
    r"$\phi\sim\mathrm{Uniform}(0,2\pi)$",
    ha="center",
    va="center",
    fontsize=7.7,
)
ax.text(
    0.665,
    0.165,
    r"$g_c\sim\mathrm{Uniform}(0.5,1.5)$ per channel",
    ha="center",
    va="center",
    fontsize=7.7,
)
ax.text(
    0.457,
    0.065,
    "Applied only to stimulation-off training trials; the same augmented set is reused for all five seeds.",
    ha="center",
    va="center",
    fontsize=7.0,
    color="0.35",
)

DISPLAY_SECONDS = -0.5, 1.5
GO_CUE_STYLE = dict(color="0.55", linewidth=0.8, linestyle=":")
CLEAN_STYLE = dict(color="0.45", linewidth=0.8, alpha=0.9)


def setup_signal_axis(ax, title, xlim=DISPLAY_SECONDS):
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left")
    ax.set_xlabel("time from go cue (s)")
    ax.set_ylabel("robust $z$")
    ax.axvline(0, **GO_CUE_STYLE)
    ax.grid(axis="y", color="0.92", linewidth=0.5)
    ax.set_axisbelow(True)


ax_clean = fig.add_subplot(grid[1, 0])
setup_signal_axis(ax_clean, "(b) Clean trial from the training split")
ax_clean.plot(seconds_from_go, clean, color="0.30", linewidth=0.75)
ax_clean.text(
    0.98,
    0.04,
    f"{SESSION} · trial {TRIAL} · channel {CHANNEL}",
    transform=ax_clean.transAxes,
    ha="right",
    va="bottom",
    fontsize=6.6,
    color="0.35",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
)
ax_clean.text(
    0.255, 0.94, "go cue", transform=ax_clean.transAxes, color="0.45", fontsize=6.8
)

ax_3hz = fig.add_subplot(grid[1, 1])
setup_signal_axis(ax_3hz, "(c) Same trial + illustrative 3 Hz sinusoid")
ax_3hz.plot(seconds_from_go, clean, **CLEAN_STYLE)
ax_3hz.plot(seconds_from_go, clean + sinusoid_3hz, color="#1f77b4", linewidth=0.8, label="augmented")
ax_3hz.plot(
    seconds_from_go,
    sinusoid_3hz,
    color="#1f77b4",
    linewidth=0.7,
    linestyle="--",
    alpha=0.55,
    label="added sinusoid (offset 0)",
)
ax_3hz.legend(
    loc="lower right",
    frameon=True,
    framealpha=0.88,
    edgecolor="none",
    ncol=2,
    handlelength=1.4,
    columnspacing=0.8,
    borderaxespad=0.2,
)
ax_3hz.text(
    0.02,
    0.96,
    r"$A=1.5$ z, $g_c=1.0$, $f=3$ Hz",
    transform=ax_3hz.transAxes,
    ha="left",
    va="top",
    fontsize=7.0,
    color="#1f77b4",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5),
)

ax_20hz = fig.add_subplot(grid[2, 0])
setup_signal_axis(ax_20hz, "(d) Actual draw for this trial: 20 Hz sinusoid")
ax_20hz.plot(seconds_from_go, clean, **CLEAN_STYLE)
ax_20hz.plot(seconds_from_go, augmented, color="#d62728", linewidth=0.8, label="augmented")
ax_20hz.plot(
    seconds_from_go,
    added_sinusoid,
    color="#d62728",
    linewidth=0.7,
    linestyle="--",
    alpha=0.55,
    label="added sinusoid (offset 0)",
)
ax_20hz.legend(
    loc="lower right",
    frameon=True,
    framealpha=0.88,
    edgecolor="none",
    ncol=2,
    handlelength=1.4,
    columnspacing=0.8,
    borderaxespad=0.2,
)
ax_20hz.text(
    0.02,
    0.96,
    rf"$f={drawn_frequency:.0f}$ Hz, $A={drawn_amplitude:.2f}$ z, $\phi={drawn_phase:.2f}$ rad, $g_c={drawn_gain:.2f}$",
    transform=ax_20hz.transAxes,
    ha="left",
    va="top",
    fontsize=7.0,
    color="#b22222",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5),
)


ax_zoom = fig.add_subplot(grid[2, 1])
zoom = (seconds_from_go >= -0.10) & (seconds_from_go <= 0.15)
setup_signal_axis(ax_zoom, "(e) Zoom on 0.25 s: clean vs augmented", xlim=(-0.10, 0.15))
ax_zoom.plot(seconds_from_go[zoom], clean[zoom], color="0.30", linewidth=0.9, label="clean")
ax_zoom.plot(seconds_from_go[zoom], (clean + sinusoid_3hz)[zoom], color="#1f77b4", linewidth=1.0, label="+ 3 Hz")
ax_zoom.plot(seconds_from_go[zoom], augmented[zoom], color="#d62728", linewidth=1.0, label="+ 20 Hz")
ax_zoom.legend(
    loc="lower right",
    frameon=True,
    framealpha=0.88,
    edgecolor="none",
    ncol=1,
    handlelength=1.2,
    borderaxespad=0.2,
)
ax_zoom.set_ylim(
    min(clean[zoom].min(), augmented[zoom].min(), (clean + sinusoid_3hz)[zoom].min()) - 0.4,
    max(clean[zoom].max(), augmented[zoom].max(), (clean + sinusoid_3hz)[zoom].max()) + 0.4,
)

fig.savefig(OUT / "synthetic_frequency_augmentation.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "synthetic_frequency_augmentation.pdf", bbox_inches="tight", metadata={"CreationDate": None})
print("wrote", OUT / "synthetic_frequency_augmentation.png")
print("wrote", OUT / "synthetic_frequency_augmentation.pdf")
