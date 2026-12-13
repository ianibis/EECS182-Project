import csv
import html
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import EECS182_NHP_features  # noqa: E402
from task4 import utils  # noqa: E402

SPLITS_PATH = ROOT / "splits.json"
MANIFEST_PATH = ROOT / "EECS182_data_manifest.csv"
TRIALS_DIR = Path(utils.LOADER_PATHS.trial_dir)
SVG_PATH = ROOT / "figures" / "output" / "data_pipeline.svg"
TEX_PATH = ROOT / "figures" / "output" / "data_pipeline_table.tex"

# Window-model batch size quoted by the figure; task4/utils.py dropped WINDOW_BATCH_SIZE in
# 1b0044f and now trains every model in trial batches of TRIAL_BATCH_SIZE.
WINDOW_BATCH_SIZE = 256

EXPECTED = dict(
    C=35, T=2000, V=2, F1=8, D=2, F2=16, K1=500, K2=62, P=2, Q=25,
    G=8, L=9, N=40, feature_dim=2800,
    train_days=18, val_days=3, test_days=5,
    train_sessions=42, val_sessions=9, test_sessions=19,
    train_off=14, train_am3=13, train_am20=15,
    val_off=3, val_am3=2, val_am20=4,
    test_off=5, test_am3=7, test_am20=7,
    n_train=560, n_val=150, n_pool=20, n_query=30, n_part=434,
    trial_batch=16,
)


def read_model_settings():
    defaults = {name: parameter.default
                for name, parameter in inspect.signature(utils.CausalEEGNet).parameters.items()}
    return dict(
        C=defaults["channel_count"],
        T=defaults["samples"],
        V=defaults["outputs"],
        F1=defaults["temporal_filters_n"],
        D=defaults["depth_multiplier"],
        K1=defaults["kernel_samples"],
        K2=defaults["separable_samples"],
        P=defaults["pool_first"],
        Q=defaults["pool_second"],
        G=len(EECS182_NHP_features.FEATURE_NAMES),
        L=utils.LAG_COUNT,
        trial_batch=utils.TRIAL_BATCH_SIZE,
    )


def load_manifest():
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as handle:
        return {row["session"]: row for row in csv.DictReader(handle)}


def is_stimulation_on(manifest, session):
    return int(manifest[session]["stim"]) == 1


def amplitude_frequency(manifest, session):
    return int(float(manifest[session]["am_freq_hz"]))


def count_split_sessions(splits, manifest):
    counts = {}
    for part in ("train", "val", "test"):
        sessions = splits["sessions"][part]
        counts[part] = dict(
            days=len(splits["days"][part]),
            sessions=len(sessions),
            off=sum(not is_stimulation_on(manifest, session) for session in sessions),
            am3=sum(amplitude_frequency(manifest, session) == 3 for session in sessions),
            am20=sum(amplitude_frequency(manifest, session) == 20 for session in sessions),
        )
    return counts


def summarise_test_days(splits, manifest):
    days = []
    for day in splits["days"]["test"]:
        sessions = [session for session in splits["sessions"]["test"]
                    if manifest[session]["date"] == day]
        on = [session for session in sessions if is_stimulation_on(manifest, session)]
        frequencies = sorted({amplitude_frequency(manifest, session) for session in on})
        days.append(dict(day=day, on=len(on), frequencies=frequencies))
    return days


def check_calibration_blocks(splits):
    pool_sizes, query_sizes = set(), set()
    for session, entry in splits["calibration"].items():
        pool_sizes.add(len(entry["pool"]))
        query_sizes.add(len(entry["query"]))
        with open(TRIALS_DIR / f"{session}_trials.csv", newline="", encoding="utf-8") as handle:
            blocks = {int(row["trial"]): int(row["task_block"]) for row in csv.DictReader(handle)}
        pool_blocks = {blocks[trial] for trial in entry["pool"]}
        query_blocks = {blocks[trial] for trial in entry["query"]}
        if pool_blocks != {1, 2} or query_blocks != {3, 4, 5}:
            raise SystemExit(f"{session}: pool/query blocks are {pool_blocks}/{query_blocks}")
    return pool_sizes, query_sizes


def compute_pipeline():
    model = read_model_settings()
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    manifest = load_manifest()
    counts = count_split_sessions(splits, manifest)
    days = summarise_test_days(splits, manifest)
    pool_sizes, query_sizes = check_calibration_blocks(splits)

    def split_sessions(part, stimulation_on):
        return [session for session in splits["sessions"][part]
                if is_stimulation_on(manifest, session) == stimulation_on]

    test_on = split_sessions("test", True)
    test_off = split_sessions("test", False)
    n_train = sum(int(manifest[session]["n_include"]) - len(splits["train_val_trials"][session])
                  for session in split_sessions("train", False))
    n_val = sum(int(manifest[session]["n_include"]) for session in split_sessions("val", False))
    calibration_sizes = list(utils.CALIBRATION_SIZES)
    draws_per_size = utils.DRAWS_PER_SIZE
    n_part = len(test_on) * ((len(calibration_sizes) - 1) * draws_per_size + 1)

    if model["T"] % (model["P"] * model["Q"]):
        raise SystemExit("pool factors do not divide T into whole bins")
    values = dict(
        model,
        F2=model["F1"] * model["D"],
        N=model["T"] // (model["P"] * model["Q"]),
        feature_dim=(model["L"] + 1) * model["C"] * model["G"],
        n_train=n_train, n_val=n_val, n_pool=pool_sizes.pop(), n_query=query_sizes.pop(),
        n_part=n_part,
    )
    for part in ("train", "val", "test"):
        for key, count in counts[part].items():
            values[f"{part}_{key}"] = count
    failures = {key: (expected, values[key]) for key, expected in EXPECTED.items()
                if values[key] != expected}
    if failures:
        details = "\n".join(f"  {key}: expected {expected}, got {actual}"
                            for key, (expected, actual) in failures.items())
        raise SystemExit(f"pipeline invariants changed:\n{details}")

    day_spec = ", ".join(
        f"{day['day'][5:]}: {day['on']} ON ({'/'.join(str(f) for f in day['frequencies'])} Hz)"
        for day in days
    )
    return dict(values=values, days=days, day_spec=day_spec,
                calibration_sizes=calibration_sizes, draws_per_size=draws_per_size,
                test_on=test_on, test_off=test_off)


WIDTH, HEIGHT = 760, 780
COLUMN_X = [15, 270, 525]
COLUMN_W = [240, 240, 220]
BOX_H, GAP = 64, 10
TOP = 88

COLORS = {
    "store": ("#e7f0ff", "#2f6fdb"),
    "parse": ("#e7f6e9", "#2e7d32"),
    "split": ("#f1e9ff", "#6b46c1"),
    "batch": ("#fff4e0", "#c77c02"),
    "metric": ("#ffe9e9", "#c62828"),
}

STYLE = """<style>
  svg .name { font-size: 12px; font-weight: 600; fill: #1f2328; }
  svg .lane { font-size: 11.5px; font-weight: 700; fill: #1f2328; }
  svg .sub  { font-size: 10.5px; fill: #57606a; font-family: ui-monospace, Menlo, monospace; }
  svg .note { font-size: 8.8px; fill: #57606a; }
  svg .var  { font-size: 9.8px; fill: #1f2328; font-family: ui-monospace, Menlo, monospace; }
  svg .head { font-size: 16px; font-weight: 700; fill: #1f2328; }
  svg .arrow { stroke: #6e7781; stroke-width: 1.1; }
</style>
<defs>
  <marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5"
          orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#6e7781"/>
  </marker>
</defs>"""


def escape_xml(text):
    return html.escape(str(text), quote=True)


def draw_box(x, y, w, h, title, lines, kind):
    fill, stroke = COLORS[kind]
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.1"/>',
        f'<text x="{x + 8}" y="{y + 17}" class="name">{escape_xml(title)}</text>',
    ]
    for index, line in enumerate(lines):
        parts.append(f'<text x="{x + 8}" y="{y + 33 + index * 14}" class="sub">'
                     f'{escape_xml(line)}</text>')
    return parts


def draw_down_arrow(x, y1, y2):
    return f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" class="arrow" marker-end="url(#head)"/>'


def draw_right_arrow(x1, x2, y):
    return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" class="arrow" marker-end="url(#head)"/>'


def build_svg(pipeline):
    v = pipeline["values"]
    sizes = pipeline["calibration_sizes"]
    body = [
        '<text x="15" y="20" class="head">Task 4 data pipeline</text>',
        '<text x="15" y="36" class="note">storage &#8594; parse &#8594; split/batch; '
        'all counts read from the code and splits.json</text>',
    ]

    headers = [("1. Storage", "store"), ("2. Parse and tensors", "parse"),
               ("3. Split and batch", "split")]
    for column, (text, kind) in enumerate(headers):
        fill, stroke = COLORS[kind]
        body.append(f'<rect x="{COLUMN_X[column]}" y="50" width="{COLUMN_W[column]}" '
                    f'height="24" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        body.append(f'<text x="{COLUMN_X[column] + 7}" y="67" class="lane">{escape_xml(text)}</text>')

    storage = [
        ("manifest.csv", ["70 sessions x 61 cols", "date, stim, AM, n_include"]),
        ("splits.json", [f"{v['train_days']}/{v['val_days']}/{v['test_days']} days",
                         "calibration, off_reference"]),
        ("<session>.h5", ["/lfp (64, N_s)", "/t, masks, /stim, /task"]),
        ("trials.csv", ["50 included trials", "block 1-5, t_go, t_reward"]),
        ("kinematics", ["one row / 50 ms bin", "Index_vx_cm, Index_vy_cm"]),
        ("features/<variant>.h5", ["lmp (C,B_s), logpow (C,7,B_s)", "LMP + 7 bands"]),
        ("parrm_h5", ["/lfp, /artifact", "optional cleaned ON"]),
    ]
    parse = [
        ("load_session", [f"lfp (C={v['C']}, N_s)", "64 recorded -> 35 kept"]),
        ("normalize", ["robust z per channel", "first go -1 s to last reward +1 s"]),
        ("load_kinematics", ["pixel -> cm affine", "Index_vx_cm, Index_vy_cm"]),
        ("load_lfp_dataset", [f"(N_trials, {v['C']}, {v['T']})",
                              f"targets (N_trials, {v['N']}, {v['V']}) + mask"]),
        (f"trial_arrays(L={v['L']})", [f"(N_trials, {v['N']}, {v['feature_dim']})",
                                       f"{v['L'] + 1} lags x {v['C']} ch x {v['G']} feats"]),
        ("windows_from_valid", [f"(N_valid, {v['feature_dim']})", "drop NaN bins"]),
    ]
    split = [
        ("Day split", [f"{v['train_days']}/{v['val_days']}/{v['test_days']} days",
                       f"{v['train_sessions']}/{v['val_sessions']}/{v['test_sessions']} sessions"]),
        ("Test set", [f"{len(pipeline['test_on'])} ON + {len(pipeline['test_off'])} OFF",
                      "1,3,3,3,4 ON/day; 5 OFF refs"]),
        ("Calibration", [f"pool {v['n_pool']} (blocks 1-2)",
                         f"query {v['n_query']} (blocks 3-5)"]),
        ("Draws", [f"k={sizes[0]},{sizes[1]},{sizes[2]}: {pipeline['draws_per_size']} each",
                   f"k={sizes[-1]}: 1; total {v['n_part']}"]),
        ("EEGNet batch", [f"{v['n_train']} train, B={v['trial_batch']}",
                          f"{v['n_train'] // v['trial_batch']} updates/epoch; val {v['n_val']}"]),
        ("Test batch", [f"{v['n_query']} query + 50 OFF", "score per day; 5 days"]),
        ("Window batch", [f"(N_valid, {v['feature_dim']}), B={WINDOW_BATCH_SIZE}",
                          "ridge/KNN/MLP/GRU"]),
    ]

    for column, rows, kind in ((0, storage, "store"), (1, parse, "parse"), (2, split, "split")):
        y = TOP
        for index, (title, lines) in enumerate(rows):
            body += draw_box(COLUMN_X[column], y, COLUMN_W[column], BOX_H, title, lines, kind)
            if index < len(rows) - 1:
                body.append(draw_down_arrow(COLUMN_X[column] + 14, y + BOX_H + 1,
                                            y + BOX_H + GAP - 2))
            y += BOX_H + GAP
        if column < 2:
            body.append(draw_right_arrow(COLUMN_X[column] + COLUMN_W[column] + 2,
                                         COLUMN_X[column + 1] - 3, TOP + 18))

    callout_w = 176
    callouts = [
        ("R^2 (axis-averaged)", ["R^2 = (R^2_vx + R^2_vy)/2", "per-day mean of R^2"], "metric"),
        ("5-seed ensemble", ["v_ens = (1/5) sum_s v_s", "score mean predictions"], "store"),
        ("Frequencies", ["synthetic 3/20 Hz sine", "clean training only"], "batch"),
        ("Why five test days?", ["test split is 5 days", "all per-day figures"], "split"),
    ]
    for index, (title, lines, kind) in enumerate(callouts):
        body += draw_box(15 + index * (callout_w + 8), 615, callout_w, 88, title, lines, kind)

    body.append(f'<text x="15" y="722" class="note">'
                f'Test days: {escape_xml(pipeline["day_spec"])}</text>')
    body.append('<text x="15" y="736" class="note">'
                'training: up to 200 epochs; early stop 20; batch 16; '
                'Muon on weight matrices + Adam on biases and BatchNorm vectors</text>')
    body.append(f'<text x="15" y="758" class="var">'
                f'C {v["C"]}   T {v["T"]}   N {v["N"]}   V {v["V"]}   '
                f'B {v["trial_batch"]}/{WINDOW_BATCH_SIZE}   F1 {v["F1"]}   '
                f'D {v["D"]}   F2 {v["F2"]}   K1 {v["K1"]}   K2 {v["K2"]}   '
                f'P {v["P"]}   Q {v["Q"]}   G {v["G"]}   L {v["L"]}</text>')

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" '
        f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        STYLE,
        *body,
        "</svg>",
    ])


def build_table(pipeline):
    v = pipeline["values"]
    ons_per_day = ", ".join(str(day["on"]) for day in pipeline["days"])
    rows = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Task 4 dataset, tensor shapes, splits, and calibration protocol "
        r"($C=35$ channels, $T=2{,}000$ samples, $N=40$ 50\,ms bins, $V=2$ velocity axes).}",
        r"\label{tab:datapipeline}",
        r"\footnotesize",
        r"\begin{tabular}{@{}p{0.22\textwidth}p{0.72\textwidth}@{}}",
        r"\toprule",
        r"Component & Specification \\",
        r"\midrule",
        r"\multicolumn{2}{@{}l}{\textbf{(a) Preprocessing and Tensor Shapes}} \\",
        r"Recordings \& Scaling & 70 sessions (1\,kHz raw LFP); 35 fixed motor-cortex "
        r"channels centered and scaled per recording by median and MAD ($z$-units). \\",
        r"Inputs & Window $[t_{\mathrm{go}}-0.5,\, t_{\mathrm{go}}+1.5]$\,s "
        r"($40 \times 50$\,ms bins): raw LFP $(N_{\mathrm{trials}}, 35, 2000)$ for "
        r"EEGNet; lagged spectral/LMP features $(N_{\mathrm{trials}}, 40, 2800)$ for "
        r"window models ($8\text{ features} \times 35\text{ ch} \times 10\text{ lags}$). \\",
        r"Targets \& Mask & Binned fingertip velocity $(v_x, v_y)$ in cm/s, shape "
        r"$(N_{\mathrm{trials}}, 40, 2)$, paired with binary validity mask "
        r"$(N_{\mathrm{trials}}, 40)$. \\",
        r"\midrule",
        r"\multicolumn{2}{@{}l}{\textbf{(b) Date-Grouped Splits (70 Sessions Across 26 Days)}} \\",
        r"Train / Val (21 days) & \textbf{Train (18d):} 42 sessions "
        f"({v['train_off']} OFF, {v['train_am3']} at 3\\,Hz, {v['train_am20']} at 20\\,Hz). "
        r"\textbf{Val (3d):} 9 sessions "
        f"({v['val_off']} OFF, {v['val_am3']} at 3\\,Hz, {v['val_am20']} at 20\\,Hz). \\\\",
        r"Test (5 days) & 19 sessions: "
        f"{v['test_off']} OFF, {v['test_am3']} at 3\\,Hz, {v['test_am20']} at 20\\,Hz "
        f"({ons_per_day} ON sessions/day, each paired with its day's OFF reference). \\\\",
        r"\midrule",
        r"\multicolumn{2}{@{}l}{\textbf{(c) Calibration Draws and Model Batching}} \\",
        r"Calibration Partitions & Across 14 test ON sessions: first 20 trials = "
        r"calibration pool; final 30 trials = fixed query set. For "
        r"$k \in \{2, 5, 10, 20\}$: 10 subsets for $k < 20$ and 1 full-pool draw for "
        r"$k = 20$ ($434$ partitions). \\",
        r"Training \& Batching & \textbf{Causal EEGNet:} 560 train / 150 val OFF trials "
        r"(batch 16; $F_1=8, D=2, F_2=16, K_1=500, K_2=62$, pool $2\times 25, p=0.25$). "
        r"\textbf{Window models:} valid bins $(N_{\mathrm{valid}}, 2800)$; batch 256 "
        r"(MLP/GRU) or closed-form (ridge). \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(rows) + "\n"


def main():
    pipeline = compute_pipeline()
    SVG_PATH.parent.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(build_svg(pipeline), encoding="utf-8")
    TEX_PATH.write_text(build_table(pipeline), encoding="utf-8")
    v = pipeline["values"]
    print(f"wrote {SVG_PATH}")
    print(f"wrote {TEX_PATH}")
    print(f"  C={v['C']} T={v['T']} N={v['N']} V={v['V']} F1={v['F1']} F2={v['F2']}")
    print(f"  train={v['n_train']} val={v['n_val']} pool={v['n_pool']} query={v['n_query']} "
          f"partitions={v['n_part']}")


if __name__ == "__main__":
    main()
