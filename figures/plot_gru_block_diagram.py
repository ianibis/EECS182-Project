import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SVG_PATH = ROOT / "figures" / "output" / "gru_block_diagram.svg"
PDF_PATH = ROOT / "figures" / "output" / "gru_block_diagram.pdf"
PNG_PATH = ROOT / "figures" / "output" / "gru_block_diagram.png"

FEATURE_COUNT, HIDDEN_SIZE, OUTPUT_SIZE = 280, 256, 2

WIDTH, PAD = 812, 18
COLUMN_CENTERS = [68, 188, 292, 414]
GRU_W, GRU_H, GRU_Y = 86, 54, 164
IN_W, IN_H, IN_Y = 86, 38, 252
OUT_W, OUT_H, OUT_Y = 74, 24, 52
HEAD_BAR = (25, 90, 432, 38)
CELL_CARD = (494, 52, 304, 300)

COLORS = {
    "in": ("#e7f0ff", "#2f6fdb"),
    "cell": ("#f1e9ff", "#6b46c1"),
    "state": ("#f6f0ff", "#6b46c1"),
    "head": ("#ffe9e9", "#c62828"),
    "out": ("#e7f6e9", "#2e7d32"),
}

STYLE = """<style>
  svg .sect   { font-size: 11.5px; font-weight: 700; fill: #1f2328; }
  svg .name   { font-size: 11px; font-weight: 600; fill: #1f2328; }
  svg .small  { font-size: 8.6px; fill: #57606a; }
  svg .pill   { font-size: 9.5px; font-weight: 600; fill: #1f2328; }
  svg .eq     { font-size: 8.6px; fill: #1f2328;
             font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  svg .arrow  { stroke: #6e7781; stroke-width: 1.15; fill: none; }
  svg .rec    { stroke: #6b46c1; stroke-width: 1.7; fill: none; }
  svg .lbl    { font-size: 8.6px; fill: #6b46c1; font-weight: 600; }
</style>
<defs>
  <marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5"
          orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#6e7781"/>
  </marker>
  <marker id="rhead" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5"
          orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#6b46c1"/>
  </marker>
</defs>"""


def draw_box(x, y, w, h, kind, rx=3.0):
    fill, stroke = COLORS[kind]
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')


def draw_text(x, y, body, css_class="name", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{css_class}" text-anchor="{anchor}">{body}</text>'


def draw_subscripted_text(x, y, body, css_class="name", anchor="start", sub_size=7.2):
    spans, baseline_shift = [], 0.0
    for piece in re.split(r"(_\{[^}]*\})", body):
        if not piece:
            continue
        if piece.startswith("_{") and piece.endswith("}"):
            content, target_shift, size = piece[2:-1], 2.8, sub_size
        else:
            content, target_shift, size = piece, 0.0, None
        attrs = f' dy="{target_shift - baseline_shift:.1f}"'
        if size:
            attrs += f' font-size="{size}"'
        spans.append(f"<tspan{attrs}>{content}</tspan>")
        baseline_shift = target_shift
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{css_class}" xml:space="preserve" '
            f'text-anchor="{anchor}">{"".join(spans)}</text>')


def draw_arrow(x1, y1, x2, y2, css_class="arrow", marker="head", dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'class="{css_class}" marker-end="url(#{marker})"{dash_attr}/>')


def draw_path(commands, css_class="rec", marker="rhead", dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{commands}" class="{css_class}" marker-end="url(#{marker})"{dash_attr}/>'


def build_svg():
    body = ['<rect width="100%" height="100%" fill="#ffffff"/>']

    body.append(draw_subscripted_text(PAD, 14, "each column is one 50 ms bin", "sect", sub_size=7.4))
    body.append(draw_subscripted_text(PAD, 27, "x_{b} is the 280-dimensional input for that bin",
                                      "sect", sub_size=7.4))
    body.append(draw_text(PAD, 44, "unrolled over bins b = 1…N", "sect"))

    for center_x, bin_label in zip(COLUMN_CENTERS, ("1", "2", None, "N")):
        if bin_label is None:
            body.append(draw_text(center_x, GRU_Y + 28, "⋯", "name", "middle"))
            body.append(draw_text(center_x, IN_Y + 25, "⋯", "name", "middle"))
            body.append(draw_text(center_x, OUT_Y + 17, "⋯", "name", "middle"))
            continue
        body.append(draw_box(center_x - OUT_W / 2, OUT_Y, OUT_W, OUT_H, "out"))
        body.append(draw_subscripted_text(center_x, OUT_Y + 16, f"v̂_{{{bin_label}}} (2)",
                                          "pill", "middle"))
        body.append(draw_box(center_x - GRU_W / 2, GRU_Y, GRU_W, GRU_H, "cell"))
        body.append(draw_text(center_x, GRU_Y + 23, "GRU", "name", "middle"))
        body.append(draw_text(center_x, GRU_Y + 37, f"{HIDDEN_SIZE} units", "small", "middle"))
        body.append(draw_box(center_x - IN_W / 2, IN_Y, IN_W, IN_H, "in"))
        body.append(draw_subscripted_text(center_x, IN_Y + 17, f"x_{{{bin_label}}}", "name", "middle"))
        body.append(draw_text(center_x, IN_Y + 30, f"bin {bin_label} · {FEATURE_COUNT}",
                              "small", "middle"))
        body.append(draw_arrow(center_x, IN_Y, center_x, GRU_Y + GRU_H))
        body.append(draw_arrow(center_x, GRU_Y, center_x, HEAD_BAR[1] + HEAD_BAR[3]))
        body.append(draw_arrow(center_x, HEAD_BAR[1], center_x, OUT_Y + OUT_H))
        body.append(draw_subscripted_text(center_x + 6, GRU_Y - 16,
                                          f"h_{{{bin_label}}} ({HIDDEN_SIZE})", "small",
                                          sub_size=6.6))

    body.append(draw_box(*HEAD_BAR[:2], HEAD_BAR[2], HEAD_BAR[3], "head"))
    body.append(draw_text(HEAD_BAR[0] + HEAD_BAR[2] / 2, HEAD_BAR[1] + 17,
                          "linear head with weight sharing across bins", "name", "middle"))
    body.append(draw_subscripted_text(
        HEAD_BAR[0] + HEAD_BAR[2] / 2, HEAD_BAR[1] + 31,
        f"v̂_{{b}} = W h_{{b}} + c   ({HIDDEN_SIZE} → {OUTPUT_SIZE})",
        "name", "middle", sub_size=7.2))

    state_y = GRU_Y + GRU_H / 2
    body.append(draw_arrow(COLUMN_CENTERS[0] + GRU_W / 2, state_y,
                           COLUMN_CENTERS[1] - GRU_W / 2, state_y, "rec", "rhead"))
    body.append(draw_arrow(COLUMN_CENTERS[1] + GRU_W / 2, state_y,
                           COLUMN_CENTERS[3] - GRU_W / 2, state_y, "rec", "rhead", "4 3"))
    body.append(f'<rect x="282" y="{state_y - 11:.1f}" width="20" height="22" fill="#ffffff"/>')
    body.append(draw_text(292, state_y + 5, "⋯", "name", "middle"))
    body.append(draw_subscripted_text(258, state_y - 6, "h_{2}", "lbl", "middle", sub_size=6.4))
    body.append(draw_subscripted_text(336, state_y - 6, "h_{N−1}", "lbl", "middle",
                                      sub_size=6.4))
    body.append(draw_subscripted_text(128, state_y - 6, "h_{1}", "lbl", "middle", sub_size=6.4))

    body.append(draw_text(498, 44, "GRU cell (one bin)", "sect"))
    body.append(f'<rect x="{CELL_CARD[0]}" y="{CELL_CARD[1]}" width="{CELL_CARD[2]}" '
                f'height="{CELL_CARD[3]}" rx="4" fill="#fbfcfd" stroke="#eaeef2" stroke-width="1"/>')

    body.append(draw_box(526, 64, 96, 34, "in"))
    body.append(draw_subscripted_text(574, 79, "x_{b}", "name", "middle"))
    body.append(draw_text(574, 92, f"{FEATURE_COUNT}", "small", "middle"))
    body.append(draw_arrow(574, 98, 574, 120))

    body.append(draw_box(526, 120, 150, 60, "cell"))
    body.append(draw_text(601, 139, "3 gate blocks", "name", "middle"))
    body.append(draw_text(601, 152, "r reset · z update", "small", "middle"))
    body.append(draw_text(601, 165, "n candidate (σ, tanh)", "small", "middle"))

    body.append(draw_box(690, 133, 58, 34, "state"))
    body.append(draw_subscripted_text(719, 148, "h_{b}", "name", "middle"))
    body.append(draw_text(719, 161, f"{HIDDEN_SIZE}", "small", "middle"))
    body.append(draw_arrow(676, 150, 690, 150))

    body.append(draw_box(526, 218, 112, 34, "state"))
    body.append(draw_subscripted_text(582, 233, "h_{b−1}", "name", "middle"))
    body.append(draw_text(582, 246, "previous state", "small", "middle"))
    body.append(draw_arrow(574, 218, 574, 180, "rec", "rhead"))

    body.append(draw_path("M 748 167 V 235 H 640", dash="4 3"))
    body.append(draw_text(706, 202, "next bin", "lbl", "middle"))

    body.append(draw_subscripted_text(504, 264, "h_{b} = GRU(x_{b}, h_{b−1})", "eq",
                                      sub_size=6.4))
    for line_index, line in enumerate([
        "z_{b} = σ(W_{z} x_{b} + U_{z} h_{b−1} + c_{z})",
        "r_{b} = σ(W_{r} x_{b} + U_{r} h_{b−1} + c_{r})",
        "n_{b} = tanh(W_{n} x_{b} + c_{n}",
        "        + r_{b} ⊙ (U_{n} h_{b−1} + d_{n}))",
        "h_{b} = (1 − z_{b}) ⊙ n_{b} + z_{b} ⊙ h_{b−1}",
    ]):
        body.append(draw_subscripted_text(504, 278 + 13 * line_index, line, "eq", sub_size=6.4))

    height = 364
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'width="{WIDTH}" height="{height}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        STYLE,
        *body,
        "</svg>",
    ])


def main():
    SVG_PATH.write_text(build_svg(), encoding="utf-8")
    print(SVG_PATH)
    converter = shutil.which("rsvg-convert")
    if converter:
        PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "SOURCE_DATE_EPOCH": "0"}
        subprocess.run([converter, "-f", "pdf", "-o", PDF_PATH, SVG_PATH], check=True, env=env)
        subprocess.run([converter, "-f", "png", "-w", "2806", "-b", "white", "-o", PNG_PATH, SVG_PATH],
                       check=True, env=env)
        print(PDF_PATH)
        print(PNG_PATH)


if __name__ == "__main__":
    main()
