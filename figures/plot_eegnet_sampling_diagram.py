from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures" / "output" / "task4_2_sampling.svg"

WIDTH = 660
COLUMN_W = 310
GAP = 16
PAD = 12
BOX_H = 46
ROW_STEP = BOX_H + 16
TOP = 34
LEFT_COLUMN_STAGES = 4

COLORS = {
    "data": ("#f3f7ff", "#2f6fdb"),
    "rand": ("#f1e9ff", "#6b46c1"),
    "step": ("#fff4e0", "#c77c02"),
    "val": ("#e7f6e9", "#2e7d32"),
    "store": ("#f2f3f5", "#6b7280"),
    "score": ("#ffe9e9", "#c62828"),
}

STAGES = [
    ("14 stimulation-off sessions", "560 trials, z-scored 1 kHz LFP · (560, 35, 2000)", "data"),
    ("one trial = 40 bins", "velocity targets + missing-kinematics mask · (40, 2)", "data"),
    ("epoch start: new permutation of 560", "default_rng(seed).permutation(560)", "rand"),
    ("35 batches of 16 trials", "slices of the permutation, not of the file · (16, 35, 2000)", "step"),
    ("forward, backward, update", "Muon on matrices, Adam on vectors · 35 steps/epoch", "step"),
    ("score 150 held-out trials", "fixed order, R2 = mean(R2_vx, R2_vy) on valid bins", "val"),
    ("keep best epoch", "stop after 20 epochs without improvement", "val"),
]

RUN_OUTPUTS = [
    ("checkpoint", "task4_2_eegnet_seedN.pt", "store"),
    ("training log", "eegnet_seedN.json, R2 per epoch", "store"),
    ("70 score rows", "14 sessions x 5 runs, both inputs", "score"),
]

STYLE = """<style>
  svg .name { font-size: 11px; font-weight: 600; fill: #1f2328; }
  svg .sub  { font-size: 8.5px; fill: #57606a; }
  svg .chip { font-size: 10px; font-weight: 600; fill: #1f2328; text-anchor: middle; }
  svg .note { font-size: 9px; fill: #57606a; }
  svg .arrow { stroke: #6e7781; stroke-width: 1.2; }
  svg .head { font-size: 13px; font-weight: 700; fill: #1f2328; }
</style>
<defs>
  <marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5"
          orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#6e7781"/>
  </marker>
</defs>"""


def draw_box(x, y, title, note, kind, width=COLUMN_W):
    fill, stroke = COLORS[kind]
    return (f'<rect x="{x}" y="{y}" width="{width}" height="{BOX_H}" rx="7" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.3"/>'
            f'<text x="{x + 10}" y="{y + 18}" class="name">{title}</text>'
            f'<text x="{x + 10}" y="{y + 33}" class="sub">{note}</text>')


def draw_down_arrow(x, y1, y2):
    return (f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" class="arrow" '
            f'marker-end="url(#head)"/>')


def build_svg():
    parts = []
    for index, (title, note, kind) in enumerate(STAGES):
        column = 0 if index < LEFT_COLUMN_STAGES else 1
        row = index if column == 0 else index - LEFT_COLUMN_STAGES
        x = PAD + column * (COLUMN_W + GAP)
        y = TOP + row * ROW_STEP
        parts.append(draw_box(x, y, title, note, kind))
        if index == 0:
            continue
        if index != LEFT_COLUMN_STAGES:
            parts.append(draw_down_arrow(x + 14, y - ROW_STEP + BOX_H + 2, y - 3))
        else:
            left_x = PAD + 14
            bottom = TOP + LEFT_COLUMN_STAGES * ROW_STEP - 12
            right_x = PAD + 2 * COLUMN_W + GAP + 8
            parts.append(f'<path d="M {left_x} {TOP + (LEFT_COLUMN_STAGES - 1) * ROW_STEP + BOX_H + 2} '
                         f'V {bottom} H {right_x} V {TOP - 9}" class="arrow" fill="none"/>')
            parts.append(draw_down_arrow(right_x, TOP - 9, y))

    rows = max(LEFT_COLUMN_STAGES, len(STAGES) - LEFT_COLUMN_STAGES)
    seeds_y = TOP + rows * ROW_STEP - 16 + BOX_H + 14
    parts.append(f'<text x="{PAD}" y="{seeds_y - 6}" class="note">steps 1 and 2 are fixed; steps '
                 f'3 to 7 repeat once per seed, five runs in total. The ensemble is the mean '
                 f'of the five predictions, not the mean of five scores.</text>')
    chip_x = PAD
    for seed in range(5):
        parts.append(f'<rect x="{chip_x}" y="{seeds_y + 4}" width="62" height="24" rx="12" '
                     f'fill="#f1e9ff" stroke="#6b46c1" stroke-width="1.1"/>'
                     f'<text x="{chip_x + 31}" y="{seeds_y + 20}" class="chip">seed {seed}</text>')
        chip_x += 70
    fan_y = seeds_y + 28
    parts.append(f'<path d="M {PAD + 31} {fan_y + 4} H {chip_x - 39}" class="arrow" fill="none"/>')
    parts.append(draw_down_arrow(WIDTH / 2, fan_y + 4, fan_y + 14))

    outputs_y = fan_y + 18
    output_w = (WIDTH - PAD * 2 - 2 * 10) / 3
    for index, (title, note, kind) in enumerate(RUN_OUTPUTS):
        x = PAD + index * (output_w + 10)
        parts.append(draw_box(x, outputs_y, title, note, kind, width=output_w))

    note_y = outputs_y + BOX_H + 14
    parts.append(f'<text x="{PAD}" y="{note_y}" class="note">R2 = (R2_vx + R2_vy) / 2. '
                 f'Frequencies: a random-phase 3 or 20 Hz sine added to clean training trials '
                 f'(Appendix B); targets unchanged.</text>')
    total_height = note_y + 12
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {total_height:.0f}" '
        f'width="{WIDTH}" height="{total_height:.0f}" '
        f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        STYLE,
        f'<text x="{PAD}" y="18" class="head">The CausalEEGNet training pipeline: steps 1 to 7 make one run</text>',
        *parts, "</svg>",
    ])


if __name__ == "__main__":
    OUTPUT.write_text(build_svg(), encoding="utf-8")
    print(OUTPUT)
