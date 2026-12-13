import math
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures" / "output" / "eegnet_block_diagram.svg"

CHANNELS, SAMPLES, BINS, VELOCITY_AXES = 35, 2000, 40, 2
FIRST_POOL = 2
# The sweep winner, not the 0.5 default in utils.EEGNET_DEFAULT_SETTINGS.
DROPOUT = 0.25

COLUMN_W = 232
GAP = 18
PAD = 12
WIDTH = 2 * COLUMN_W + GAP + 2 * PAD
SHEET_DX, SHEET_DY = 4, -3
BATCH_SHEETS = 3
ROW_GAP = 18
GRAPH_W = 96.0
FACE_H = 62.0
MIN_ROW_H = 34.0

COLORS = {
    "io": ("#e7f0ff", "#2f6fdb"),
    "conv": ("#f3f7ff", "#2f6fdb"),
    "norm": ("#fff4e0", "#c77c02"),
    "act": ("#e7f6e9", "#2e7d32"),
    "pool": ("#f1e9ff", "#6b46c1"),
    "head": ("#ffe9e9", "#c62828"),
}

STAGES = [
    ("input", "(B, C, T)", CHANNELS, SAMPLES, "io"),
    ("temporal conv", "(B, F1, C, T)", CHANNELS, SAMPLES, "conv"),
    ("BatchNorm2d", "(B, F1, C, T)", CHANNELS, SAMPLES, "norm"),
    ("spatial conv", "(B, F2, 1, T)", 1, SAMPLES, "conv"),
    ("BatchNorm2d + ELU", "(B, F2, 1, T)", 1, SAMPLES, "act"),
    (f"avg pool, p={DROPOUT:.2f}", "(B, F2, 1, T/2)", 1, SAMPLES // FIRST_POOL, "pool"),
    ("separable conv", "(B, F2, 1, T/2)", 1, SAMPLES // FIRST_POOL, "conv"),
    ("BatchNorm2d + ELU", "(B, F2, 1, T/2)", 1, SAMPLES // FIRST_POOL, "act"),
    (f"avg pool, p={DROPOUT:.2f}", "(B, F2, 1, N)", 1, BINS, "pool"),
    ("regression head", "(B, N, V)", VELOCITY_AXES, BINS, "head"),
    ("output", "(B, N, V)", VELOCITY_AXES, BINS, "io"),
]
FIRST_RIGHT_STAGE = 5

STYLE = """<style>
  svg .name { font-size: 10.5px; font-weight: 600; fill: #1f2328; }
  svg .shape { font-size: 9px; fill: #8b949e;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  svg .arrow { stroke: #6e7781; stroke-width: 1.15; }
</style>
<defs>
  <marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5"
          orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#6e7781"/>
  </marker>
</defs>"""


def compute_sheet_size(channels, samples):
    # Log scale keeps 2000:40 samples and 35:1 channels readable on one figure.
    width = GRAPH_W * math.log10(max(samples, 10)) / math.log10(SAMPLES)
    height = FACE_H * math.log10(max(channels, 1)) / math.log10(CHANNELS)
    return max(width, 14.0), max(height, 6.0)


def compute_row_height(channels, samples):
    _, height = compute_sheet_size(channels, samples)
    return max(height, MIN_ROW_H) + ROW_GAP


def compute_column_x(column):
    return PAD + column * (COLUMN_W + GAP)


def build_svg():
    stage_tops, column_bottoms = {}, {}
    for column, stage_indices in ((0, range(FIRST_RIGHT_STAGE)),
                                  (1, range(FIRST_RIGHT_STAGE, len(STAGES)))):
        y = 8
        for index in stage_indices:
            stage_tops[index] = y
            y += compute_row_height(*STAGES[index][2:4])
        column_bottoms[column] = y - ROW_GAP

    body, arrows = [], []
    for index, (name, shape, channels, samples, kind) in enumerate(STAGES):
        column_x = compute_column_x(0 if index < FIRST_RIGHT_STAGE else 1)
        y = stage_tops[index]
        width, height = compute_sheet_size(channels, samples)
        fill, stroke = COLORS[kind]
        for sheet in range(BATCH_SHEETS - 1, 0, -1):
            body.append(f'<rect x="{column_x + sheet * SHEET_DX:.1f}" '
                        f'y="{y + sheet * SHEET_DY:.1f}" '
                        f'width="{width:.1f}" height="{height:.1f}" rx="2" fill="{fill}" '
                        f'stroke="{stroke}" stroke-width="1" '
                        f'opacity="{0.30 + 0.22 * sheet:.2f}"/>')
        body.append(f'<rect x="{column_x}" y="{y}" width="{width:.1f}" height="{height:.1f}" '
                    f'rx="2" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        text_x = column_x + GRAPH_W + SHEET_DX * 2 + 10
        middle = y + max(height, MIN_ROW_H) / 2
        body.append(f'<text x="{text_x:.1f}" y="{middle - 6:.1f}" class="name">{name}</text>')
        body.append(f'<text x="{text_x:.1f}" y="{middle + 8:.1f}" class="shape">{shape}</text>')
        if index and index != FIRST_RIGHT_STAGE:
            previous_top = stage_tops[index - 1]
            _, previous_height = compute_sheet_size(*STAGES[index - 1][2:4])
            arrow_x = column_x + max(width, MIN_ROW_H) / 2
            arrows.append(f'<line x1="{arrow_x}" y1="{previous_top + previous_height:.1f}" '
                          f'x2="{arrow_x}" y2="{y:.1f}" class="arrow" '
                          f'marker-end="url(#head)"/>')

    # Wrap between columns: down, across the gutter, up a lane clear of both columns.
    last_left = FIRST_RIGHT_STAGE - 1
    last_left_width, last_left_height = compute_sheet_size(*STAGES[last_left][2:4])
    start_x = compute_column_x(0) + last_left_width / 2
    start_y = stage_tops[last_left] + last_left_height
    lane_x = compute_column_x(1) - 14
    _, entry_height = compute_sheet_size(*STAGES[FIRST_RIGHT_STAGE][2:4])
    entry_y = stage_tops[FIRST_RIGHT_STAGE] + entry_height / 2
    arrows.append(f'<path d="M {start_x} {start_y:.1f} V {column_bottoms[0] + 8:.1f} '
                  f'H {lane_x:.1f} V {entry_y:.1f}" class="arrow" fill="none"/>')
    arrows.append(f'<line x1="{lane_x:.1f}" y1="{entry_y:.1f}" '
                  f'x2="{compute_column_x(1) - 2:.1f}" '
                  f'y2="{entry_y:.1f}" class="arrow" marker-end="url(#head)"/>')

    total_height = max(column_bottoms.values()) + 10

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {total_height:.0f}" '
        f'width="{WIDTH}" height="{total_height:.0f}" '
        f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        STYLE,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        *body, *arrows, "</svg>",
    ])


if __name__ == "__main__":
    OUTPUT.write_text(build_svg(), encoding="utf-8")
    print(OUTPUT)
    converter = shutil.which("rsvg-convert")
    if converter:
        pdf_path = OUTPUT.with_suffix(".pdf")
        subprocess.run([converter, "-f", "pdf", "-o", pdf_path, OUTPUT], check=True,
                       env={**os.environ, "SOURCE_DATE_EPOCH": "0"})
        print(pdf_path)
