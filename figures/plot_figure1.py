#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BRAIN_IMAGE = ROOT / "figures" / "assets" / "brain_setup_cropped.png"
TRACES_IMAGE = ROOT / "figures" / "assets" / "figure1_on_traces_crop.png"
OUTPUT_DIR = ROOT / "reports" / "figures"
WIDTH, HEIGHT, DPI = 5.5, 3.86, 600

INK = "#17282e"
SECONDARY = "#3a4d55"
RULE = "#aab8ba"
NEURAL = "#245c58"
LABEL = "#88482f"
POOL = "#e1eeea"
QUERY = "#edf0f0"
NEURAL_WASH = "#edf4f2"
LABEL_WASH = "#f7f0eb"


def verify_project(root):
    choice = json.loads((root / "task5_results/improve_choice.json").read_text())["step2"]
    if (choice["name"], choice["jitter_bins"], choice["timing"]) != ("jitter", 2, "none"):
        raise ValueError(f"Figure assumes the final jitter setting, found {choice}")
    splits = json.loads((root / "splits.json").read_text())
    days = [set(splits["days"][key]) for key in ("train", "val", "test")]
    if sum(map(len, days)) != len(set.union(*days)):
        raise ValueError("Recording days overlap between splits")
    for partition in splits["calibration"].values():
        pool, query = set(partition["pool"]), set(partition["query"])
        if len(pool) != 20 or len(query) != 30 or pool & query:
            raise ValueError("Unexpected calibration and query split")
    if "1-9-4-3-7" not in (root / "README.md").read_text():
        raise ValueError("The illustrated reaching target order could not be verified")


class Diagram:
    def __init__(self):
        self.fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="auto")
        self.ax.set_axis_off()

    def text(self, x, y, value, *, bold=False, color=INK, size=8.4, ha="left", va="top"):
        return self.ax.text(
            x,
            y,
            value,
            fontsize=size,
            weight="bold" if bold else "normal",
            color=color,
            ha=ha,
            va=va,
            linespacing=1.14,
            zorder=5,
        )

    def label_panel(self, letter, y):
        self.text(0.105, y, letter, bold=True, size=11)

    def connect(self, points, *, color=NEURAL, arrow=True, dashed=False, lw=0.76):
        xs, ys = zip(*points)
        line_style = (0, (2.3, 1.55)) if dashed else "-"
        if len(points) > 2 or not arrow:
            stop = -1 if arrow else None
            self.ax.plot(
                xs[:stop],
                ys[:stop],
                color=color,
                lw=lw,
                ls=line_style,
                solid_capstyle="round",
                zorder=3,
            )
        if arrow:
            self.ax.annotate(
                "",
                xy=points[-1],
                xytext=points[-2],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=lw,
                    linestyle=line_style,
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=7,
                ),
                zorder=4,
            )

    def draw_box(self, x, y, width, height, color, outline="none"):
        self.ax.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor=color,
                edgecolor=outline,
                linewidth=0.6,
                zorder=2,
            )
        )

    def draw_image(self, path, left, top, width):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGBA" if "A" in image.getbands() else "RGB"))
        height = width * pixels.shape[0] / pixels.shape[1]
        self.ax.imshow(
            pixels,
            extent=(left, left + width, top + height, top),
            origin="upper",
            interpolation="none",
            aspect="auto",
            zorder=1,
        )
        return top + height

    def check_text_layout(self):
        self.fig.canvas.draw()
        page = self.fig.bbox
        renderer = self.fig.canvas.get_renderer()
        labels = self.ax.texts
        extents = [label.get_window_extent(renderer) for label in labels]
        errors = []
        for i, first in enumerate(extents):
            if labels[i].get_text() and (
                first.x0 < 0 or first.y0 < 0 or first.x1 > page.x1 or first.y1 > page.y1
            ):
                errors.append(f"out of bounds: {labels[i].get_text()!r}")
            for j, second in enumerate(extents[i + 1 :], i + 1):
                if labels[i].get_text() and labels[j].get_text() and first.overlaps(second):
                    errors.append(f"overlap: {labels[i].get_text()!r} / {labels[j].get_text()!r}")
        if errors:
            raise RuntimeError("\n".join(errors))


def draw_paradigm(diagram, brain_image, traces_image):
    diagram.label_panel("A", 0.065)
    diagram.text(3.19, 0.068, "LFP (µV)", ha="center")
    diagram.text(4.83, 0.068, "Touchscreen", ha="center")
    brain_bottom = diagram.draw_image(brain_image, 0.107, 0.17, 2.00)
    diagram.draw_image(traces_image, 2.16, 0.17, 2.00)
    key_y = brain_bottom + 0.12
    diagram.draw_box(0.212, key_y + 0.026, 0.073, 0.073, "#f4e95b", "#17282e")
    diagram.text(0.328, key_y, "M1 array", size=8.3)
    diagram.ax.add_patch(
        Circle(
            (1.016, key_y + 0.066),
            0.037,
            facecolor="white",
            edgecolor="#a23624",
            linewidth=0.95,
            zorder=4,
        )
    )
    diagram.text(1.097, key_y, "Epidural screws", size=8.3)

    targets = {
        target: (4.495 + ((target - 1) % 3) * 0.335, 0.429 + ((target - 1) // 3) * 0.231)
        for target in range(1, 10)
    }
    reach_order = (1, 9, 4, 3, 7)
    diagram.connect([targets[target] for target in reach_order], arrow=False, lw=0.84)
    for target, (x, y) in targets.items():
        reached = target in reach_order
        diagram.ax.add_patch(
            Circle(
                (x, y),
                0.0315,
                edgecolor=NEURAL if reached else RULE,
                facecolor=NEURAL if reached else "white",
                lw=0.6,
                zorder=4,
            )
        )
    diagram.text(4.835, 1.021, "1 → 9 → 4 → 3 → 7", ha="center", size=8.1)
    diagram.connect([(4.737, 1.603), (5.055, 1.603)], color=INK)
    diagram.connect([(4.737, 1.603), (4.737, 1.325)], color=INK)
    diagram.text(5.087, 1.543, r"$v_x$", size=9)
    diagram.text(4.776, 1.313, r"$v_y$", size=9)


def draw_data_split(diagram):
    diagram.label_panel("B", 1.94)
    for i, name in enumerate(("Train", "Val", "Test")):
        x = 0.38 + i * 0.429
        diagram.draw_box(x, 2.103, 0.406, 0.168, QUERY)
        diagram.text(x + 0.203, 2.128, name, ha="center", size=8.35)

    blocks_left, block_width, block_gap = 1.846, 0.683, 0.021
    pool_center = blocks_left + block_width + block_gap / 2
    query_center = blocks_left + 3.5 * block_width + 3 * block_gap
    diagram.text(pool_center, 1.965, "Calibration (20)", ha="center", size=8.5)
    diagram.text(query_center, 1.965, "Query (30)", ha="center", size=8.5)
    for i in range(5):
        block_left = blocks_left + i * (block_width + block_gap)
        diagram.draw_box(block_left, 2.103, block_width, 0.168, POOL if i < 2 else QUERY)
        diagram.text(block_left + block_width / 2, 2.128, f"Block {i + 1}", ha="center", size=8.15)
    diagram.connect(
        [
            (blocks_left + 0.024, 2.282),
            (blocks_left + 2 * block_width + block_gap - 0.024, 2.282),
        ],
        color=LABEL,
        arrow=False,
        dashed=True,
        lw=0.67,
    )
    diagram.text(pool_center, 2.315, r"$k$ labeled trials", ha="center", color=LABEL, size=8.1)


def draw_decoder(diagram):
    diagram.label_panel("C", 2.508)
    diagram.text(0.26, 2.649, "Context velocity", size=8.1, color=LABEL)
    diagram.text(0.26, 2.899, "Context LFP", size=8.1)
    diagram.text(0.26, 3.263, "Query LFP", size=8.1)
    diagram.draw_box(1.20, 2.889, 1.406, 0.527, NEURAL_WASH)
    diagram.text(1.903, 2.92, "EEGNet-style encoder", ha="center", size=8.2)
    diagram.text(1.903, 3.069, "Causal Transformer", ha="center", size=8.2)
    diagram.text(1.903, 3.254, "Frozen at test", ha="center", color=SECONDARY, size=8.0)
    diagram.connect([(0.987, 2.963), (1.20, 2.963)])
    diagram.connect([(0.987, 3.325), (1.20, 3.325)])

    diagram.draw_box(3.033, 2.623, 1.085, 0.18, LABEL_WASH)
    diagram.text(3.575, 2.651, r"Template $m$", ha="center", size=8.25)
    diagram.connect([(1.238, 2.715), (3.033, 2.715)], color=LABEL, dashed=True)
    diagram.ax.scatter(2.774, 2.715, s=5, color=LABEL, zorder=4)
    diagram.connect([(2.774, 2.715), (2.774, 2.939), (3.036, 2.939)], color=LABEL, dashed=True)
    diagram.connect([(3.674, 2.803), (3.674, 2.883)], color=LABEL, dashed=True)

    diagram.draw_box(3.036, 2.883, 1.143, 0.363, NEURAL_WASH)
    diagram.text(3.608, 2.894, r"Ridge $\Delta W$", ha="center", size=8.3)
    diagram.text(3.608, 3.096, r"$W$ frozen at test", ha="center", color=SECONDARY, size=8.0)
    diagram.connect([(2.606, 3.083), (3.036, 3.083)])
    diagram.text(2.65, 2.965, r"$z_c$", size=8.5)

    diagram.draw_box(4.272, 3.156, 1.123, 0.325, QUERY)
    diagram.text(4.834, 3.182, "Prediction", ha="center", size=8.3)
    diagram.text(4.834, 3.324, r"$m+z_q(W+\Delta W)$", ha="center", size=8.3)
    diagram.connect([(4.118, 2.715), (5.08, 2.715), (5.08, 3.156)], color=LABEL, dashed=True)
    diagram.connect([(4.179, 3.017), (4.471, 3.017), (4.471, 3.156)])
    diagram.connect([(2.606, 3.325), (4.272, 3.325)])
    diagram.text(2.65, 3.207, r"$z_q$", size=8.5)
    diagram.connect([(4.834, 3.481), (4.834, 3.603)], color=SECONDARY, lw=0.65)
    diagram.text(4.834, 3.63, "Masked query MSE", ha="center", size=8.2)


def configure_fonts():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "eecs182-paradigm-compact",
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--brain", type=Path, default=BRAIN_IMAGE)
    parser.add_argument("--traces", type=Path, default=TRACES_IMAGE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    verify_project(args.root)
    configure_fonts()
    diagram = Diagram()
    draw_paradigm(diagram, args.brain, args.traces)
    draw_data_split(diagram)
    draw_decoder(diagram)
    diagram.check_text_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if suffix == "pdf"
            else {"Date": None}
            if suffix == "svg"
            else None
        )
        diagram.fig.savefig(
            args.output_dir / f"figure1.{suffix}", facecolor="white", dpi=DPI, metadata=metadata
        )
    print(f"Artwork: {WIDTH} × {HEIGHT} in, PNG {DPI} dpi")


if __name__ == "__main__":
    main()
