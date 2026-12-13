"""Task 4.4: LoRA recalibration of the task 4.2 EEGNet on k labeled stimulation-ON trials.

The stimulation-off EEGNet checkpoints from task 4.2 (`task4_2_eegnet_seed{0..4}.pt`) are
adapted with Hugging Face PEFT LoRA on the k calibration trials of every draw in
`task4_results/draws.json` (the same 434 partitions and fixed 30-trial query that the 4.3
ridge refit uses) and scored with `utils.score_trial_model` / `utils.score_ensemble`, so
every row has the same 14 columns as `task4_2_eegnet_off.csv` and `task4_3_parrm_ridge.csv`.

LoRA configuration
  base model       CausalEEGNet(**utils.best_eegnet_settings(eegnet_sweep.csv)), dropout 0.25
  targets          every nn.Conv2d with groups == 1: temporal conv (1x500), separable
                   pointwise conv (1x1), classifier conv (1x1). The grouped (depthwise)
                   convs are left out because PEFT needs rank % groups == 0 there (groups
                   8 and 16), which ranks 2 and 4 cannot meet; every rank therefore
                   adapts the same layers.
  rank             chosen from (2, 4, 8) on training-split ON sessions only
  epochs           chosen from (25, 50, 100, 200) together with the rank
  lora_alpha       2 * rank (scaling 2 for every rank); lora_dropout 0; bias 'none'
  init             PEFT default (B = 0), so the adapted model starts at the checkpoint
  frozen           every base weight; BatchNorm stays in eval mode (running stats fixed)
  optimizer        Adam, lr 1e-3 (utils.ADAM_LR), constant, full batch of the k trials
  loss             utils.masked_mse
  seeds            0-4; LoRA seed s adapts base checkpoint s; plus a 5-seed ensemble
  precision        TF32 disabled, so Ampere+ GPUs (L4/A100) compute in full FP32

Rank and epoch selection never touches validation or test sessions: the 28 training-split
ON sessions (unseen by the stimulation-off EEGNet) get pseudo calibration splits built with
the splits.json rule (pool = included trials in task blocks 1-2, query = blocks 3-5) and
3 draws per k in (2, 5, 10, 20) (one at k = 20).

Subcommands (run from anywhere; paths resolve from this file)
  bundle    stdlib only: zip the code, checkpoints and the 47 sessions' data in the
            layout utils.py expects, for upload to Colab
  check     preflight: files, PEFT targets, zero-init, causality, k = 0 reproduction
  select    choose rank and epochs on training sessions
  test      adapt on the test draws with the chosen rank and epochs
            (--arm amp10: the same on the 10x semi-synthetic recording, see ARMS)
  finalize  merge shard files and write the final CSVs (select/test also do this)

Outputs (new files only)
  task4_results/task4_4_lora_selection.csv, task4_4_lora_selection_summary.csv,
  task4_4_lora_choice.json, task4_4_eegnet_lora.csv, task4_4_summary.csv
  task4/training_logs/eegnet_lora_selection.json, eegnet_lora_test.jsonl
  task4/checkpoints/lora/  (k = 20 adapters)
  --arm amp10: task4_results/task4_4_eegnet_lora_amp10.csv, task4_4_amp10_summary.csv,
  task4/training_logs/eegnet_lora_amp10_test.jsonl, task4_4_eegnet_lora_amp10_* adapters.
  Its k = 0 rows are the unadapted 4.2 EEGNet on the amp10 query (feature_variant amp10).

Every run appends to `*.part{i}of{N}.csv` after each finished unit and skips finished units
on restart, so a Colab disconnect only loses the unit in flight. `--shard i/N` splits the
sessions over N processes sharing one GPU.

Colab (VS Code + Colab kernel, L4 GPU)
  local:   python task4/task4_4_eegnet_lora.py bundle --out ../eecs182_lora_bundle.zip
           upload the zip to Google Drive, e.g. MyDrive/eecs182/
  cells:   !nvidia-smi
           from google.colab import drive; drive.mount('/content/drive')
           !unzip -q -o /content/drive/MyDrive/eecs182/eecs182_lora_bundle.zip -d /content
           !pip install -q peft braindecode==2.0.0 mne
           %cd /content/EECS182-Project
           OUT = '/content/drive/MyDrive/eecs182/lora_out'
           !python task4/task4_4_eegnet_lora.py check
           !python task4/task4_4_eegnet_lora.py select --out-root {OUT}
           !python task4/task4_4_eegnet_lora.py test --out-root {OUT}
"""

import argparse
import copy
import csv
import glob
import json
import os
import random
import re
import shutil
import sys
import time
import zipfile

TASK4_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TASK4_DIR)

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

RANKS = (2, 4, 8)
EPOCH_GRID = (25, 50, 100, 200)
ALPHA_PER_RANK = 2  # lora_alpha = 2 * r, so alpha / r = 2 for every rank
LORA_DROPOUT = 0.0
LEARNING_RATE = 1e-3  # utils.ADAM_LR, asserted at runtime
SEEDS = (0, 1, 2, 3, 4)
EXPECTED_TARGET_COUNT = 3

SELECTION_KS = (2, 5, 10, 20)
SELECTION_DRAWS_PER_K = 3
POOL_BLOCKS = (1, 2)  # the splits.json calibration rule, reused on training sessions
QUERY_BLOCKS = (3, 4, 5)
MIN_QUERY_TRIALS = 10
SELECTION_SALT = "lora-select"

SMOKE_EPOCH_GRID = (1, 2)

METHOD = "eegnet_lora"
ENSEMBLE_METHOD = "eegnet_lora_ensemble"
FEATURE_LABEL = "raw"
BASE_METHOD = "eegnet"  # 4.2 rows that the k = 0 rows must reproduce
K0_TOLERANCE = 1e-3

SCORE_COLUMNS = [
    "method", "feature_variant", "session", "am_freq", "k", "draw", "seed",
    "r2_vx", "r2_vy", "r2_ave", "r2_off_vx", "r2_off_vy", "r2_off_ave", "n_bins",
]
SELECTION_COLUMNS = [
    "session", "k", "draw", "seed", "rank", "epochs",
    "r2_vx", "r2_vy", "r2_ave", "train_loss", "n_bins",
]

SELECTION_PART = "task4_4_lora_selection.part{index}of{count}.csv"
SELECTION_CSV = "task4_4_lora_selection.csv"
SELECTION_SUMMARY_CSV = "task4_4_lora_selection_summary.csv"
CHOICE_JSON = "task4_4_lora_choice.json"
TEST_PART = "task4_4_eegnet_lora.part{index}of{count}.csv"
TEST_CSV = "task4_4_eegnet_lora.csv"
TEST_SUMMARY_CSV = "task4_4_summary.csv"
SELECTION_CURVES_PART = "eegnet_lora_selection.part{index}of{count}.jsonl"
SELECTION_CURVES_JSON = "eegnet_lora_selection.json"
TEST_CURVES_PART = "eegnet_lora_test.part{index}of{count}.jsonl"
TEST_CURVES_JSONL = "eegnet_lora_test.jsonl"

# Test arms. 'recorded' is the real stimulation-ON recording. 'amp10' is the semi-synthetic
# recording + 9 x PARRM artifact (data/semi_synthetic/parrm_amp10, utils.amp10_test_datasets):
# calibration and query trials both come from it, while the same-day OFF control stays the
# real recording. Both arms use the same draws and the rank/epochs chosen on training
# sessions; each arm writes its own files.
ARMS = {
    "recorded": dict(variant=FEATURE_LABEL, part=TEST_PART, csv=TEST_CSV,
                     summary=TEST_SUMMARY_CSV, curves_part=TEST_CURVES_PART,
                     curves=TEST_CURVES_JSONL, checkpoint_prefix="task4_4_eegnet_lora"),
    "amp10": dict(variant="amp10",  # utils.AMP10_VARIANT, asserted at runtime
                  part="task4_4_eegnet_lora_amp10.part{index}of{count}.csv",
                  csv="task4_4_eegnet_lora_amp10.csv", summary="task4_4_amp10_summary.csv",
                  curves_part="eegnet_lora_amp10_test.part{index}of{count}.jsonl",
                  curves="eegnet_lora_amp10_test.jsonl",
                  checkpoint_prefix="task4_4_eegnet_lora_amp10"),
}


def arm_paths(U, arm):
    """Loader paths for an arm's stimulation-ON LFP (None = utils.LOADER_PATHS)."""
    if arm == "recorded":
        return None
    assert ARMS["amp10"]["variant"] == U.AMP10_VARIANT
    if not os.path.isdir(U.SEMISYNTHETIC_EXPORT_DIR):
        raise FileNotFoundError(f"no amp10 recordings at {U.SEMISYNTHETIC_EXPORT_DIR}")
    return U.semisynthetic_paths()

# ---------------------------------------------------------------------------
# 2. Bundle for Colab (standard library only, so it runs in the local .venv)
# ---------------------------------------------------------------------------

BUNDLE_ROOT = "EECS182-Project"
BUNDLE_FILES = (
    "EECS182_NHP_data_loader.py",
    "EECS182_NHP_features.py",
    "EECS182_data_manifest.csv",
    "splits.json",
    "conditions_eACS_AM-kHz_v2.csv",
    "requirements.txt",
    "task4/utils.py",
    "task4/task4_2_eegnet.ipynb",  # utils.py executes the MODELS: cells of both notebooks
    "task4/task4_3_parrm_ridge.ipynb",
    "task4/task4_4_eegnet_lora.py",
    "task4_results/draws.json",
    "task4_results/eegnet_sweep.csv",
    "task4_results/task4_2_eegnet_off.csv",
    "task4_results/task4_3_summary.csv",
) + tuple(f"task4/checkpoints/task4_2_eegnet_seed{seed}.pt" for seed in SEEDS)

# Destination folders are the ones task4/utils.py reads.
LFP_DEST = "data/export_outputs/h5_export_outputs/{session}.h5"
TRIALS_DEST = "data/export_outputs/trials/{session}_trials.csv"
KINEMATICS_DEST = "data/kinematics_v3/bins50ms/{session}_bins50ms.csv"
AMP10_DEST = "data/semi_synthetic/parrm_amp10/h5_export_outputs/{session}.h5"


def bundle_sessions():
    """(training ON, test ON, same-day OFF controls) from splits.json and the manifest."""
    with open(os.path.join(PROJECT_ROOT, "splits.json")) as handle:
        splits = json.load(handle)
    with open(os.path.join(PROJECT_ROOT, "EECS182_data_manifest.csv"), newline="") as handle:
        stimulation = {row["session"]: int(float(row["stim"])) for row in csv.DictReader(handle)}
    train_on = [s for s in splits["sessions"]["train"] if stimulation[s] == 1]
    test_on = [s for s in splits["sessions"]["test"] if stimulation[s] == 1]
    controls = []
    for session in test_on:
        control = splits["off_reference"].get(session)
        if control is None:
            raise ValueError(f"{session} has no same-day stimulation-off control")
        controls.append(control)
    return train_on, test_on, sorted(set(controls))


def bundle_manifest(lfp_dir, trials_dir, kinematics_dir):
    """[(source path, path inside the repository layout)] for everything Colab needs."""
    train_on, test_on, controls = bundle_sessions()
    entries = [(os.path.join(PROJECT_ROOT, name), name) for name in BUNDLE_FILES]
    for session in sorted(set(train_on) | set(test_on) | set(controls)):
        entries.append((os.path.join(lfp_dir, f"{session}.h5"), LFP_DEST.format(session=session)))
        entries.append((os.path.join(trials_dir, f"{session}_trials.csv"),
                        TRIALS_DEST.format(session=session)))
        entries.append((os.path.join(kinematics_dir, f"{session}_bins50ms.csv"),
                        KINEMATICS_DEST.format(session=session)))
    print(f"sessions: {len(train_on)} training ON, {len(test_on)} test ON, "
          f"{len(controls)} same-day OFF controls")
    return entries


def amp10_entries(amp10_dir):
    """The amp10 recordings of the test ON sessions, at the path utils.py reads them from."""
    _, test_on, _ = bundle_sessions()
    return [(os.path.join(amp10_dir, f"{session}.h5"), AMP10_DEST.format(session=session))
            for session in sorted(test_on)]


def run_bundle(args):
    if args.amp10_only:
        entries = [(os.path.join(PROJECT_ROOT, "task4/task4_4_eegnet_lora.py"),
                    "task4/task4_4_eegnet_lora.py")] + amp10_entries(args.amp10_dir)
    else:
        entries = bundle_manifest(args.lfp_dir, args.trials_dir, args.kinematics_dir)
        if args.with_amp10:
            entries += amp10_entries(args.amp10_dir)
    missing = [source for source, _ in entries if not os.path.isfile(source)]
    if missing:
        print(f"{len(missing)} required files are missing:")
        for source in missing:
            print("  ", source)
        sys.exit(1)
    total = sum(os.path.getsize(source) for source, _ in entries)
    print(f"{len(entries)} files, {total / 1e9:.2f} GB")

    if args.out_dir:
        # Directory layout: small files are copied fresh, data files hardlinked once.
        for source, name in entries:
            target = os.path.join(args.out_dir, BUNDLE_ROOT, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if name in BUNDLE_FILES or name.startswith("task4/checkpoints"):
                shutil.copy2(source, target)
            elif not os.path.exists(target):
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)
        print("wrote", os.path.join(args.out_dir, BUNDLE_ROOT))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with zipfile.ZipFile(args.out, "w", allowZip64=True) as archive:
            for index, (source, name) in enumerate(entries, 1):
                # h5 files are already binary; storing them is much faster than deflating.
                compression = zipfile.ZIP_STORED if name.endswith((".h5", ".pt")) else zipfile.ZIP_DEFLATED
                archive.write(source, f"{BUNDLE_ROOT}/{name}", compress_type=compression)
                if index % 25 == 0 or index == len(entries):
                    print(f"  {index}/{len(entries)}")
        print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e9:.2f} GB)")


# ---------------------------------------------------------------------------
# 3. Runtime: utils, the base model and LoRA
# ---------------------------------------------------------------------------

_UTILS = None


def load_utils():
    """Import task4/utils.py (torch, braindecode) and fix the precision once."""
    global _UTILS
    if _UTILS is None:
        import torch

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if TASK4_DIR not in sys.path:
            sys.path.insert(0, TASK4_DIR)
        import utils

        assert utils.ADAM_LR == LEARNING_RATE, "LEARNING_RATE should track utils.ADAM_LR"
        _UTILS = utils
    return _UTILS


def base_settings(U):
    """The setting 4.2 trained its five seeds with: the best row of eegnet_sweep.csv."""
    import pandas as pd

    sweep = pd.read_csv(os.path.join(U.TASK4_RESULTS, "eegnet_sweep.csv"))
    sweep = sweep.sort_values("best_val_r2", ascending=False).reset_index(drop=True)
    return U.best_eegnet_settings(sweep)


def load_base_model(U, seed, settings):
    """Task 4.2 checkpoint for one seed, rebuilt with the dropout it was trained with."""
    import torch

    path = os.path.join(U.CHECKPOINT_DIR, f"task4_2_eegnet_seed{seed}.pt")
    model = U.CausalEEGNet(**settings)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def lora_target_names(model):
    """Names of the ungrouped convolutions, the layers every rank can adapt."""
    import torch.nn as nn

    names = [name for name, module in model.named_modules()
             if isinstance(module, nn.Conv2d) and module.groups == 1]
    if len(names) != EXPECTED_TARGET_COUNT:
        raise RuntimeError(f"expected {EXPECTED_TARGET_COUNT} ungrouped convs, found {names}")
    return names


def lora_config(model, rank):
    from peft import LoraConfig

    names = lora_target_names(model)
    pattern = "^(?:" + "|".join(re.escape(name) for name in names) + ")$"
    return LoraConfig(r=rank, lora_alpha=ALPHA_PER_RANK * rank, lora_dropout=LORA_DROPOUT,
                      bias="none", target_modules=pattern)


def wrap_with_lora(model, rank):
    """PEFT LoRA around `model` (modified in place); only the lora_ weights train."""
    from peft import get_peft_model

    peft_model = get_peft_model(model, lora_config(model, rank))
    trainable = [name for name, p in peft_model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError(f"unexpected trainable parameters: {trainable}")
    return peft_model


def trainable_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_adaptation_mode(model):
    """Dropout on, BatchNorm frozen: the running statistics stay those of the OFF training."""
    import torch.nn as nn

    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def to_device(dataset, device):
    import torch

    return (torch.as_tensor(dataset["features"], dtype=torch.float32, device=device),
            torch.as_tensor(dataset["targets"], dtype=torch.float32, device=device),
            torch.as_tensor(dataset["valid_bins"], dtype=torch.bool, device=device))


def predict_tensor(model, features):
    """utils.predict for a tensor already on the device."""
    import torch

    model.eval()
    with torch.inference_mode():
        return model(features).cpu().numpy()


def adapt(U, base_model, rank, seed, calibration, epochs, score_epochs=(), on_score=None):
    """LoRA-adapt a copy of `base_model` on calibration tensors for `epochs` full-batch steps.

    on_score(epoch, model, train_loss) runs after each epoch in `score_epochs`; with a
    constant learning rate this equals a shorter run that stops at that epoch.
    """
    import torch

    torch.manual_seed(seed)
    model = wrap_with_lora(copy.deepcopy(base_model), rank)
    model.to(U.select_device())
    features, targets, valid_bins = calibration
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=LEARNING_RATE)
    losses = []
    for epoch in range(1, epochs + 1):
        set_adaptation_mode(model)
        loss = U.masked_mse(model(features), targets, valid_bins)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if on_score is not None and epoch in score_epochs:
            on_score(epoch, model, losses[-1])
    model.eval()
    return model, losses


# ---------------------------------------------------------------------------
# 4. Data
# ---------------------------------------------------------------------------


def load_lfp_trials(U, session, trials, paths=None):
    """utils.load_lfp_dataset, step for step, but keyed by trial number.

    Loading the 20-trial pool once lets every draw slice its k trials without re-reading
    the session file. Returns {trial: (lfp (35, 2000), velocity (40, 2), valid (40,))} in
    the order utils.load_lfp_dataset would stack them. `paths` defaults to
    utils.LOADER_PATHS; utils.semisynthetic_paths() reads the amp10 recording.
    """
    import numpy as np

    loader = U.lab_loader
    paths = paths or U.LOADER_PATHS
    session_table = loader.load_session(session, paths, with_lfp=True,
                                        manifest=U.MANIFEST_TABLE, source="export")
    loader.normalize(session_table)
    session_table.trials = session_table.trials[session_table.trials.include == 1]
    kinematics = loader.load_kinematics(session, paths)
    if kinematics is None:
        raise FileNotFoundError(f"no kinematics for {session} in {paths.kin_dir}")
    examples = loader.trial_examples(session_table, kinematics, align="t_go", pre=0.5,
                                     post=1.5, trials=trials, kin_cols=U.TARGET_VELOCITY_COLS)
    by_trial = {
        int(example["trial"]): (
            example["lfp"].reshape(example["lfp"].shape[0], -1).astype(np.float32),
            example["kin"].astype(np.float32),
            example["kin_valid"].astype(bool),
        )
        for example in examples
    }
    absent = sorted(set(int(t) for t in trials) - set(by_trial))
    if absent:
        raise ValueError(f"{session}: trials {absent} are not included trials")
    return by_trial


def stack_trials(by_trial, trials):
    import numpy as np

    rows = [by_trial[int(trial)] for trial in trials]
    return dict(features=np.stack([row[0] for row in rows]),
                targets=np.stack([row[1] for row in rows]),
                valid_bins=np.stack([row[2] for row in rows]))


def assert_matches_utils(U, session, trials, by_trial, paths=None):
    """The keyed loader must give exactly what utils.load_lfp_dataset gives."""
    import numpy as np

    reference = U.load_lfp_dataset(session, trials, paths)
    ours = stack_trials(by_trial, list(by_trial))  # insertion order == utils' order
    same = (np.array_equal(reference["features"], ours["features"])
            and np.array_equal(reference["targets"], ours["targets"], equal_nan=True)
            and np.array_equal(reference["valid_bins"], ours["valid_bins"]))
    if not same:
        raise AssertionError(f"{session}: keyed LFP loader differs from utils.load_lfp_dataset")


def selection_plan(U, smoke=False):
    """[(session, pool, query, [(k, draw_index, trials)])] for the training ON sessions."""
    plan = []
    draws_per_k = 1 if smoke else SELECTION_DRAWS_PER_K
    for session in sorted(U.sessions_in_split("train", U.STIMULATION_ON)):
        session_table = U.lab_loader.load_session(session, U.LOADER_PATHS, with_lfp=False,
                                                  manifest=U.MANIFEST_TABLE)
        included = session_table.included
        pool = sorted(int(t) for t in included[included.task_block.isin(POOL_BLOCKS)].trial)
        query = sorted(int(t) for t in included[included.task_block.isin(QUERY_BLOCKS)].trial)
        if len(query) < MIN_QUERY_TRIALS:
            print(f"skip {session}: {len(query)} query trials")
            continue
        rng = random.Random(f"{U.DRAW_SEED}:{session}:{SELECTION_SALT}")
        draws = []
        for k in SELECTION_KS:
            if k > len(pool):
                print(f"skip {session} k={k}: pool has {len(pool)} trials")
                continue
            for draw_index, subset in enumerate(U.distinct_subsets(pool, k, draws_per_k, rng)):
                draws.append((k, draw_index, subset))
        plan.append((session, pool, query, draws))
        if smoke:
            break
    return plan


# ---------------------------------------------------------------------------
# 5. Bookkeeping: shards, resumable CSVs, logs
# ---------------------------------------------------------------------------


def parse_shard(text):
    index, count = (int(part) for part in text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"bad shard {text}; use i/N with 0 <= i < N")
    return index, count


def output_dirs(U, args):
    if args.out_root:
        results = os.path.join(args.out_root, "task4_results")
        logs = os.path.join(args.out_root, "training_logs")
        checkpoints = os.path.join(args.out_root, "checkpoints", "lora")
    else:
        results, logs = U.TASK4_RESULTS, U.TRAINING_LOG_DIR
        checkpoints = os.path.join(U.CHECKPOINT_DIR, "lora")
    if args.smoke:
        results, logs, checkpoints = (os.path.join(path, "lora_smoke")
                                      for path in (results, logs, checkpoints))
    for path in (results, logs, checkpoints):
        os.makedirs(path, exist_ok=True)
    return results, logs, checkpoints


def read_parts(directory, template, required_column):
    import pandas as pd

    pattern = os.path.join(directory, template.replace("{index}of{count}", "*"))
    frames = []
    for path in sorted(glob.glob(pattern)):
        if os.path.getsize(path):
            frame = pd.read_csv(path, on_bad_lines="skip")
            frames.append(frame.dropna(subset=[required_column]))  # drops a cut-off last line
    return pd.concat(frames, ignore_index=True) if frames else None


def append_rows(path, rows, columns):
    import pandas as pd

    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    pd.DataFrame(rows, columns=columns).to_csv(path, mode="a", header=new_file, index=False)


def append_jsonl(path, record):
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


def read_jsonl_parts(directory, template):
    pattern = os.path.join(directory, template.replace("{index}of{count}", "*"))
    records = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as handle:
            for line in handle:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut off by a disconnect
    return records


def rounded(values, digits=6):
    return [round(float(value), digits) for value in values]


# ---------------------------------------------------------------------------
# 6. check
# ---------------------------------------------------------------------------


def run_check(args):
    import numpy as np
    import pandas as pd
    import peft
    import torch

    U = load_utils()
    import braindecode

    device = U.select_device()
    print(f"torch {torch.__version__} | peft {peft.__version__} | braindecode "
          f"{braindecode.__version__} | device {device} | tf32 "
          f"{torch.backends.cudnn.allow_tf32}/{torch.backends.cuda.matmul.allow_tf32}")

    # 1. Every file the runs read.
    train_on = U.sessions_in_split("train", U.STIMULATION_ON)
    test_on = U.sessions_in_split("test", U.STIMULATION_ON)
    controls = sorted({U.same_day_control_session(s) for s in test_on})
    paths = U.LOADER_PATHS
    required = [os.path.join(U.CHECKPOINT_DIR, f"task4_2_eegnet_seed{s}.pt") for s in SEEDS]
    required += [U.DRAWS_PATH, os.path.join(U.TASK4_RESULTS, "eegnet_sweep.csv"),
                 os.path.join(U.TASK4_RESULTS, "task4_2_eegnet_off.csv")]
    for session in sorted(set(train_on) | set(test_on) | set(controls)):
        required += [os.path.join(paths.export_dir, f"{session}.h5"),
                     os.path.join(paths.trial_dir, f"{session}_trials.csv"),
                     os.path.join(paths.kin_dir, f"{session}_bins50ms.csv")]
    missing = [path for path in required if not os.path.isfile(path)]
    print(f"files: {len(required) - len(missing)}/{len(required)} present")
    for path in missing:
        print("  missing", path)
    if missing:
        sys.exit(1)

    # 2. LoRA targets, trainable sizes, zero init and causality.
    settings = base_settings(U)
    print("base settings:", settings)
    base = load_base_model(U, 0, settings)
    print("LoRA targets:", lora_target_names(base))
    print("base parameters:", sum(p.numel() for p in base.parameters()))
    torch.manual_seed(0)
    probe_input = torch.randn(2, 35, 2000)
    with torch.no_grad():
        base_output = base(probe_input)
    for rank in RANKS:
        torch.manual_seed(0)
        wrapped = wrap_with_lora(copy.deepcopy(base), rank).eval()
        with torch.no_grad():
            init_gap = float((wrapped(probe_input) - base_output).abs().max())
        assert init_gap < 1e-6, f"rank {rank}: LoRA init changes the output by {init_gap}"

        # Causality with a non-zero update: only the last bin may see the last sample.
        with torch.no_grad():
            for name, parameter in wrapped.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(0, 0.5)
            silent = torch.zeros(1, 35, 2000)
            perturbed = silent.clone()
            perturbed[:, :, -1] = 50.0
            change = (wrapped(perturbed) - wrapped(silent)).abs().sum(dim=(0, 2))
        moved = (change > 1e-6).nonzero().flatten().tolist()
        assert moved == [39], f"rank {rank}: bins {moved} see the final sample"
        print(f"rank {rank}: trainable {trainable_count(wrapped)} | init gap {init_gap:.1e} | "
              f"causal (only bin 39 moves)")

    # 3. The keyed loader equals utils.load_lfp_dataset, and k = 0 reproduces task 4.2.
    draws = U.load_json(U.DRAWS_PATH)
    sessions = sorted(draws["sessions"])
    assert sessions == sorted(test_on), "draws.json sessions differ from the test ON split"
    first = sessions[0]
    pool = draws["sessions"][first]["pool"]
    assert_matches_utils(U, first, pool, load_lfp_trials(U, first, pool))
    print(f"keyed loader matches utils.load_lfp_dataset on {first}")

    if args.quick:
        sessions = sessions[:2]
    base_models = [load_base_model(U, seed, settings) for seed in SEEDS]
    rows = []
    for session in sessions:
        query = U.load_lfp_split(session, "query")
        control = U.same_day_control_lfp_dataset(session)
        rows += [U.score_trial_model(model, session, BASE_METHOD, FEATURE_LABEL, seed, query,
                                     control) for seed, model in zip(SEEDS, base_models)]
    ours = pd.DataFrame(rows)
    reference = pd.read_csv(os.path.join(U.TASK4_RESULTS, "task4_2_eegnet_off.csv"))
    reference = reference[(reference.method == BASE_METHOD) & reference.seed.isin(SEEDS)]
    merged = ours.merge(reference, on=["session", "seed"], suffixes=("", "_42"))
    assert len(merged) == len(ours), "some k = 0 rows have no task 4.2 counterpart"
    gaps = {column: float(np.nanmax(np.abs(merged[column] - merged[f"{column}_42"])))
            for column in ("r2_ave", "r2_off_ave")}
    same_bins = bool((merged.n_bins == merged.n_bins_42).all())
    print(f"k = 0 vs task 4.2 ({len(merged)} rows): max |diff| r2_ave {gaps['r2_ave']:.2e}, "
          f"r2_off_ave {gaps['r2_off_ave']:.2e}, n_bins equal {same_bins}")
    if not same_bins or max(gaps.values()) > K0_TOLERANCE:
        print("FAILED: the base model does not reproduce task 4.2 on this data")
        sys.exit(1)
    print("check passed")


# ---------------------------------------------------------------------------
# 7. select: rank and epochs on training sessions
# ---------------------------------------------------------------------------


def selection_units(plan, seeds, ranks):
    return {(session, k, draw, seed, rank)
            for session, _, _, draws in plan for k, draw, _ in draws
            for seed in seeds for rank in ranks}


def run_select(args):
    U = load_utils()
    results_dir, log_dir, _ = output_dirs(U, args)
    shard_index, shard_count = args.shard
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epoch_grid = SMOKE_EPOCH_GRID if args.smoke else EPOCH_GRID
    device = U.select_device()

    plan = selection_plan(U, args.smoke)
    mine = plan[shard_index::shard_count]
    part_csv = os.path.join(results_dir, SELECTION_PART.format(index=shard_index, count=shard_count))
    curves = os.path.join(log_dir, SELECTION_CURVES_PART.format(index=shard_index, count=shard_count))
    finished = read_parts(results_dir, SELECTION_PART, "n_bins")
    done = set()
    if finished is not None:
        complete = finished.groupby(["session", "k", "draw", "seed", "rank"]).epochs.nunique()
        done = {tuple(key) for key, count in complete.items() if count == len(epoch_grid)}
    todo = selection_units(mine, seeds, RANKS) - done
    print(f"select: {len(plan)} training ON sessions, shard {shard_index}/{shard_count} has "
          f"{len(mine)} | {len(todo)} adaptations to run | device {device}")

    settings = base_settings(U)
    base_models = {seed: load_base_model(U, seed, settings) for seed in seeds}
    started = time.time()
    finished_count = 0
    for session, pool, query, draws in mine:
        session_units = {unit for unit in todo if unit[0] == session}
        if not session_units:
            continue
        by_trial = load_lfp_trials(U, session, pool + query)
        query_data = stack_trials(by_trial, query)
        query_features = to_device(query_data, device)[0]
        for k, draw_index, trials in draws:
            calibration = to_device(stack_trials(by_trial, trials), device)
            for rank in RANKS:
                for seed in seeds:
                    if (session, k, draw_index, seed, rank) not in session_units:
                        continue
                    rows = []

                    def score(epoch, model, train_loss):
                        predicted = predict_tensor(model, query_features)
                        valid = query_data["valid_bins"]
                        r2 = U.r2_per_target(query_data["targets"][valid], predicted[valid])
                        rows.append(dict(session=session, k=k, draw=draw_index, seed=seed,
                                         rank=rank, epochs=epoch, r2_vx=float(r2[0]),
                                         r2_vy=float(r2[1]), r2_ave=float(U.np.nanmean(r2)),
                                         train_loss=train_loss, n_bins=int(valid.sum())))

                    _, losses = adapt(U, base_models[seed], rank, seed, calibration,
                                      max(epoch_grid), epoch_grid, score)
                    append_rows(part_csv, rows, SELECTION_COLUMNS)
                    append_jsonl(curves, dict(session=session, k=k, draw=draw_index, seed=seed,
                                              rank=rank, train_loss=rounded(losses),
                                              query_r2={row["epochs"]: row["r2_ave"] for row in rows}))
                    finished_count += 1
        elapsed = time.time() - started
        remaining = (len(todo) - finished_count) * elapsed / max(finished_count, 1)
        print(f"  {session}: {finished_count}/{len(todo)} done | {elapsed / 60:.1f} min elapsed, "
              f"~{remaining / 60:.0f} min left")

    finalize_selection(U, args, plan, seeds, epoch_grid)


def finalize_selection(U, args, plan=None, seeds=None, epoch_grid=None):
    import pandas as pd

    results_dir, log_dir, _ = output_dirs(U, args)
    plan = plan if plan is not None else selection_plan(U, args.smoke)
    seeds = seeds or (SEEDS[:1] if args.smoke else SEEDS)
    epoch_grid = epoch_grid or (SMOKE_EPOCH_GRID if args.smoke else EPOCH_GRID)
    scores = read_parts(results_dir, SELECTION_PART, "n_bins")
    if scores is None:
        print("selection: no rows yet")
        return None
    keys = ["session", "k", "draw", "seed", "rank", "epochs"]
    scores = scores.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)
    complete = scores.groupby(["session", "k", "draw", "seed", "rank"]).epochs.nunique()
    done = {tuple(key) for key, count in complete.items() if count == len(epoch_grid)}
    missing = selection_units(plan, seeds, RANKS) - done
    if missing:
        print(f"selection: {len(missing)} adaptations still missing (other shards running?); "
              "rerun `finalize --stage select` once every shard is done")
        return None
    scores.to_csv(os.path.join(results_dir, SELECTION_CSV), index=False)

    # Mean over draws and seeds within a session, then over sessions per k, then over k.
    per_session = scores.groupby(["rank", "epochs", "k", "session"])[["r2_ave", "train_loss"]].mean()
    per_k = per_session.groupby(["rank", "epochs", "k"]).mean().reset_index()
    summary = per_k.pivot_table(index=["rank", "epochs"], columns="k", values="r2_ave")
    summary.columns = [f"r2_k{k}" for k in summary.columns]
    summary["r2_mean_over_k"] = summary.mean(axis=1)
    summary["train_loss"] = per_k.groupby(["rank", "epochs"]).train_loss.mean()
    summary = summary.reset_index()
    summary = summary.sort_values(["r2_mean_over_k", "rank", "epochs"],
                                  ascending=[False, True, True]).reset_index(drop=True)
    summary.to_csv(os.path.join(results_dir, SELECTION_SUMMARY_CSV), index=False)

    best = summary.iloc[0]
    choice = dict(
        rank=int(best["rank"]), epochs=int(best["epochs"]),
        lora_alpha=ALPHA_PER_RANK * int(best["rank"]), lora_dropout=LORA_DROPOUT,
        learning_rate=LEARNING_RATE, targets="ungrouped Conv2d (temporal, pointwise, classifier)",
        score=float(best["r2_mean_over_k"]),
        criterion="query R2 averaged over draws and seeds per session, sessions per k, then k",
        sessions=sorted(scores.session.unique().tolist()), ks=list(SELECTION_KS),
        ranks=list(RANKS), epoch_grid=list(epoch_grid), seeds=list(seeds),
    )
    with open(os.path.join(results_dir, CHOICE_JSON), "w") as handle:
        json.dump(choice, handle, indent=1)

    # Mean training curve per rank, with the query R2 at the scored epochs.
    records = read_jsonl_parts(log_dir, SELECTION_CURVES_PART)
    curves = {}
    for rank in RANKS:
        losses = [r["train_loss"] for r in records if r["rank"] == rank]
        if not losses:
            continue
        length = min(len(loss) for loss in losses)
        curves[str(rank)] = dict(
            runs=len(losses),
            train_loss=rounded(pd.DataFrame([loss[:length] for loss in losses]).mean()),
            query_r2={str(epochs): float(summary[(summary["rank"] == rank)
                                                 & (summary.epochs == epochs)].r2_mean_over_k.iloc[0])
                      for epochs in epoch_grid},
        )
    with open(os.path.join(log_dir, SELECTION_CURVES_JSON), "w") as handle:
        json.dump(dict(method=METHOD, stage="selection", curves=curves), handle)

    print(summary.round(4).to_string(index=False))
    print(f"chosen: rank {choice['rank']}, {choice['epochs']} epochs "
          f"(mean query R2 {choice['score']:.4f})")
    return choice


# ---------------------------------------------------------------------------
# 8. test: the 434 draws with the chosen rank and epochs
# ---------------------------------------------------------------------------


def test_units(U, draws, sessions, smoke):
    units = set()
    for session in sessions:
        units.add((session, 0, 0))
        for k, draw_index, _ in U.iter_draws(draws, session):
            if not smoke or draw_index == 0:
                units.add((session, k, draw_index))
    return units


def load_choice(results_dir, smoke):
    path = os.path.join(results_dir, CHOICE_JSON)
    if os.path.exists(path):
        with open(path) as handle:
            choice = json.load(handle)
        return choice["rank"], choice["epochs"]
    if smoke:
        return RANKS[0], max(SMOKE_EPOCH_GRID)
    raise FileNotFoundError(f"{path} not found; run `select` first")


def run_test(args):
    import torch
    from peft import get_peft_model_state_dict

    U = load_utils()
    arm = ARMS[args.arm]
    paths = arm_paths(U, args.arm)
    results_dir, log_dir, checkpoint_dir = output_dirs(U, args)
    shard_index, shard_count = args.shard
    seeds = SEEDS[:1] if args.smoke else SEEDS
    rank, epochs = load_choice(results_dir, args.smoke)
    device = U.select_device()

    draws = U.load_json(U.DRAWS_PATH)
    sessions = sorted(draws["sessions"])
    assert sessions == sorted(U.sessions_in_split("test", U.STIMULATION_ON))
    if args.smoke:
        sessions = sessions[:1]
    mine = sessions[shard_index::shard_count]
    if paths is not None:
        absent = [s for s in mine if not os.path.isfile(os.path.join(paths.export_dir, f"{s}.h5"))]
        if absent:
            raise FileNotFoundError(f"{args.arm} recordings missing in {paths.export_dir}: {absent}")
    part_csv = os.path.join(results_dir, arm["part"].format(index=shard_index, count=shard_count))
    curves = os.path.join(log_dir, arm["curves_part"].format(index=shard_index, count=shard_count))
    finished = read_parts(results_dir, arm["part"], "n_bins")
    done = set()
    if finished is not None:
        finished = finished[finished.method == ENSEMBLE_METHOD]  # written last for a unit
        done = set(zip(finished.session, finished.k.astype(int), finished.draw.astype(int)))
    todo = test_units(U, draws, mine, args.smoke) - done
    print(f"test [{args.arm}]: rank {rank}, {epochs} epochs | shard {shard_index}/{shard_count} "
          f"has {len(mine)} sessions | {len(todo)} draws to run | device {device}")

    settings = base_settings(U)
    base_models = {seed: load_base_model(U, seed, settings) for seed in seeds}
    started = time.time()
    finished_count = 0
    for session in mine:
        units = sorted(unit for unit in todo if unit[0] == session)
        if not units:
            continue
        entry = draws["sessions"][session]
        # As utils.amp10_test_datasets: only the ON recording changes with the arm; the
        # same-day OFF control is always the real recording.
        query = U.load_lfp_split(session, "query", paths)
        control = U.same_day_control_lfp_dataset(session)
        assert sorted(entry["query"]) == sorted(U.trials_in_split_part(session, "query"))
        by_trial = load_lfp_trials(U, session, entry["pool"], paths)
        assert_matches_utils(U, session, entry["pool"], by_trial, paths)
        records = {(k, d): record for k, d, record in U.iter_draws(draws, session)}

        for _, k, draw_index in units:
            if k == 0:
                models = [base_models[seed] for seed in seeds]
            else:
                record = records[(k, draw_index)]
                assert sorted(record["query"]) == sorted(entry["query"])
                calibration = to_device(stack_trials(by_trial, record["draw"]), device)
                models = []
                for seed in seeds:
                    model, losses = adapt(U, base_models[seed], rank, seed, calibration, epochs)
                    models.append(model)
                    append_jsonl(curves, dict(session=session, k=k, draw=draw_index, seed=seed,
                                              rank=rank, train_loss=rounded(losses)))
                    if k == max(U.CALIBRATION_SIZES):
                        state = {name: tensor.detach().cpu()
                                 for name, tensor in get_peft_model_state_dict(model).items()}
                        torch.save(dict(session=session, k=k, draw=draw_index, seed=seed,
                                        rank=rank, epochs=epochs,
                                        lora_alpha=ALPHA_PER_RANK * rank,
                                        base_checkpoint=f"task4_2_eegnet_seed{seed}",
                                        base_settings=settings, state_dict=state),
                                   os.path.join(checkpoint_dir, f"{arm['checkpoint_prefix']}_"
                                                                f"{session}_k{k}_seed{seed}.pt"))
            rows = [U.score_trial_model(model, session, METHOD, arm["variant"], seed, query,
                                        control) | dict(k=k, draw=draw_index)
                    for seed, model in zip(seeds, models)]
            rows.append(U.score_ensemble(models, session, ENSEMBLE_METHOD, arm["variant"], query,
                                         control, seed=U.ENSEMBLE_SEED) | dict(k=k, draw=draw_index))
            append_rows(part_csv, rows, SCORE_COLUMNS)
            finished_count += 1
        elapsed = time.time() - started
        remaining = (len(todo) - finished_count) * elapsed / max(finished_count, 1)
        print(f"  {session}: {finished_count}/{len(todo)} draws done | {elapsed / 60:.1f} min "
              f"elapsed, ~{remaining / 60:.0f} min left")

    finalize_test(U, args)


def finalize_test(U, args):
    import numpy as np
    import pandas as pd

    arm = ARMS[args.arm]
    results_dir, log_dir, _ = output_dirs(U, args)
    draws = U.load_json(U.DRAWS_PATH)
    sessions = sorted(draws["sessions"])[:1] if args.smoke else sorted(draws["sessions"])
    scores = read_parts(results_dir, arm["part"], "n_bins")
    if scores is None:
        print(f"test [{args.arm}]: no rows yet")
        return None
    keys = ["method", "session", "k", "draw", "seed"]
    scores = scores.drop_duplicates(keys, keep="last")
    ensemble = scores[scores.method == ENSEMBLE_METHOD]
    done = set(zip(ensemble.session, ensemble.k.astype(int), ensemble.draw.astype(int)))
    missing = test_units(U, draws, sessions, args.smoke) - done
    if missing:
        print(f"test [{args.arm}]: {len(missing)} draws still missing (other shards running?); "
              f"rerun `finalize --stage test --arm {args.arm}` once every shard is done")
        return None
    scores = scores.sort_values(["method", "session", "k", "draw", "seed"])
    scores[SCORE_COLUMNS].to_csv(os.path.join(results_dir, arm["csv"]), index=False)

    # Same layout as task4_3_summary.csv: per k, the mean over sessions of each session's
    # mean over draws (each draw's score is first averaged over seeds), with a two-level
    # bootstrap over sessions and draws.
    summary_rows = []
    for (method, k), group in scores.groupby(["method", "k"]):
        per_draw = group.groupby(["session", "draw"])[["r2_ave", "r2_off_ave"]].mean()
        per_session = [frame for _, frame in per_draw.groupby(level="session")]
        per_session_r2 = [frame.r2_ave.to_numpy() for frame in per_session]
        per_session_off = [frame.r2_off_ave.to_numpy() for frame in per_session]
        low, high = U.two_level_bootstrap_confidence_interval(per_session_r2)
        summary_rows.append(dict(
            method=method, feature_variant=arm["variant"], k=int(k), sessions=len(per_session),
            draws_per_session=len(per_session_r2[0]),
            r2=float(np.mean([values.mean() for values in per_session_r2])),
            ci_low=low, ci_high=high,
            r2_off=float(np.mean([values.mean() for values in per_session_off]))))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(results_dir, arm["summary"]), index=False)

    records = read_jsonl_parts(log_dir, arm["curves_part"])
    with open(os.path.join(log_dir, arm["curves"]), "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    print(summary.round(4).to_string(index=False))
    recorded_path = os.path.join(results_dir, ARMS["recorded"]["summary"])
    if args.arm != "recorded" and os.path.exists(recorded_path):
        recorded = pd.read_csv(recorded_path)
        merged = summary.merge(recorded, on=["method", "k"], suffixes=(f"_{args.arm}", "_recorded"))
        columns = ["method", "k", f"r2_{args.arm}", "r2_recorded",
                   f"r2_off_{args.arm}", "r2_off_recorded"]
        print(f"\n{args.arm} vs recorded (same draws, same rank/epochs):")
        print(merged[columns].round(4).to_string(index=False))
    ridge_path = os.path.join(U.TASK4_RESULTS, "task4_3_summary.csv")
    if args.arm == "recorded" and os.path.exists(ridge_path):
        ridge = pd.read_csv(ridge_path)
        ridge = ridge[ridge.feature_variant == "raw"][["k", "r2", "r2_off"]]
        lora = summary[summary.method == METHOD][["k", "r2", "r2_off"]]
        print("\nLoRA (seed mean) vs ridge refit (4.3, raw):")
        print(lora.merge(ridge, on="k", how="left", suffixes=("_lora", "_ridge")).round(4)
              .to_string(index=False))
    return summary


def run_finalize(args):
    U = load_utils()
    if args.stage in ("select", "both"):
        finalize_selection(U, args)
    if args.stage in ("test", "both"):
        finalize_test(U, args)


# ---------------------------------------------------------------------------
# 9. Command line
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    bundle = commands.add_parser("bundle", help="zip code + data for Colab (no torch needed)")
    bundle.add_argument("--out", help="zip file to write")
    bundle.add_argument("--out-dir", help="or: write the layout into this folder (hardlinks)")
    bundle.add_argument("--lfp-dir", default=os.path.join(PROJECT_ROOT, "data", "exports",
                                                          "export_h5_LFPs"))
    bundle.add_argument("--trials-dir", default=os.path.join(PROJECT_ROOT, "data", "exports",
                                                             "export_trials"))
    bundle.add_argument("--kinematics-dir", default=os.path.join(
        PROJECT_ROOT, "data", "kinematics_bins50ms", "bins50ms"))
    bundle.add_argument("--amp10-dir", default=os.path.join(
        PROJECT_ROOT, "data", "semi_synthetic", "parrm_amp10", "h5_export_outputs"))
    amp10_mode = bundle.add_mutually_exclusive_group()
    amp10_mode.add_argument("--with-amp10", action="store_true",
                            help="also include the 14 test sessions' amp10 recordings")
    amp10_mode.add_argument("--amp10-only", action="store_true",
                            help="add-on zip: only this script and the amp10 recordings, to "
                                 "unzip over an existing bundle")

    check = commands.add_parser("check", help="preflight checks")
    check.add_argument("--quick", action="store_true", help="k = 0 check on 2 sessions only")

    for name in ("select", "test", "finalize"):
        command = commands.add_parser(name)
        command.add_argument("--out-root", help="write outputs here instead of the repository "
                             "(e.g. a Google Drive folder); also where `test` reads the choice")
        command.add_argument("--smoke", action="store_true",
                             help="1 session, 1 seed, 1 draw per k, 2 epochs; outputs in lora_smoke/")
        if name in ("test", "finalize"):
            command.add_argument("--arm", choices=tuple(ARMS), default="recorded",
                                 help="test input: the recording, or the 10x semi-synthetic one")
        if name == "finalize":
            command.add_argument("--stage", choices=("select", "test", "both"), default="both")
        else:
            command.add_argument("--shard", type=parse_shard, default=(0, 1),
                                 help="i/N: run every N-th session starting at i")

    args = parser.parse_args()
    if args.command == "bundle":
        if not (args.out or args.out_dir):
            parser.error("bundle needs --out and/or --out-dir")
        run_bundle(args)
    elif args.command == "check":
        run_check(args)
    elif args.command == "select":
        run_select(args)
    elif args.command == "test":
        run_test(args)
    else:
        run_finalize(args)


if __name__ == "__main__":
    main()
