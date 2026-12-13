"""Task 4.5: DoRA recalibration of the task 4.2 EEGNet, as a like-for-like partner of 4.4.

DoRA (Liu et al., 2024, arXiv:2402.09353) splits each adapted weight into a direction and
a magnitude: W' = m * (W0 + B A) / ||W0 + B A||, with the norm taken per output filter.
It trains the LoRA matrices A and B plus the magnitude vector m, which starts at ||W0||,
so the adapted model starts exactly at the checkpoint, as LoRA does. This script uses the
implementation the authors point to (github.com/NVlabs/DoRA): Hugging Face PEFT with
`LoraConfig(use_dora=True)`.

Two settings (--setting):

  matched  (default) everything except `use_dora` is the task 4.4 LoRA configuration below
  paper    the DoRA authors' advice on top of it: "start with half of the rank of the LoRA
           configuration" and "a slightly lower learning rate than that of LoRA". Neither
           the paper nor the repository gives a number for the learning rate, so 5e-4
           (half of LoRA's 1e-3) is this script's reading of it. Rank = LoRA rank // 2,
           lora_alpha stays 2 * rank (as in the paper's tables); epochs and everything
           else are unchanged. Files and method names carry a `_paper` tag.

The LoRA configuration is read from `task4_4_eegnet_lora.py` and
`task4_results/task4_4_lora_choice.json` at runtime:

  base model       the five task 4.2 checkpoints (task4_2_eegnet_seed{0..4}.pt)
  targets          the same three ungrouped Conv2d layers
  rank, epochs     the pair LoRA chose on the training-split ON sessions (no new selection:
                   the comparison holds the configuration fixed, not each method's optimum)
  lora_alpha       2 * rank; lora_dropout 0; bias 'none'
  frozen           every base weight; BatchNorm in eval mode
  optimizer        Adam, lr 1e-3, constant, full batch of the k trials, utils.masked_mse
  seeds            0-4 (seed s adapts checkpoint s, same torch seed, so A starts from the
                   same values as in the LoRA run); plus a 5-seed ensemble
  draws, scoring   draws.json (434 partitions, fixed 30-trial query), utils.score_trial_model
                   and utils.score_ensemble: the same 14 columns as 4.2, 4.3 and 4.4

The only extra trainable parameters are the magnitudes: one per output filter of each
adapted layer (8 + 16 + 2 = 26).

Subcommands (run from anywhere; paths resolve from this file)
  bundle    stdlib only: a small add-on zip (this script, the LoRA script, the LoRA choice
            and summaries) to unzip over the existing Colab bundle
  check     preflight: DoRA targets, parameter counts, zero-change init, causality, same A
            init as LoRA, and that this file's training loop equals the LoRA script's
  test      adapt on the test draws (--arm recorded | amp10, as in 4.4;
            --setting matched | paper)
  finalize  merge shard files and write the final CSVs (test also does this)

Outputs (new files only)
  task4_results/task4_5_eegnet_dora.csv, task4_5_summary.csv, task4_5_dora_config.json
  task4/training_logs/eegnet_dora_test.jsonl
  task4/checkpoints/dora/  (k = 20 adapters)
  --arm amp10: task4_5_eegnet_dora_amp10.csv, task4_5_amp10_summary.csv,
  eegnet_dora_amp10_test.jsonl, task4_5_eegnet_dora_amp10_* adapters
  --setting paper: the same names with `_paper` (task4_5_eegnet_dora_paper[_amp10].csv,
  task4_5_paper[_amp10]_summary.csv, task4_5_dora_paper_config.json, ...)

Colab, after the LoRA bundle (and the amp10 add-on) are unzipped to /content:
  !unzip -q -o /content/drive/MyDrive/eecs182/eecs182_dora_addon.zip -d /content
  !python task4/task4_5_eegnet_dora.py check
  !python task4/task4_5_eegnet_dora.py test --out-root {OUT} [--setting paper]
           [--arm amp10] [--shard i/N]
"""

import argparse
import copy
import dataclasses
import json
import os
import sys
import time
import zipfile

TASK4_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TASK4_DIR)
if TASK4_DIR not in sys.path:
    sys.path.insert(0, TASK4_DIR)

import task4_4_eegnet_lora as L  # noqa: E402  (standard library only at import time)

# ---------------------------------------------------------------------------
# 1. Configuration: only the names differ from task 4.4
# ---------------------------------------------------------------------------

SMOKE_FOLDER = "dora_smoke"
INIT_TOLERANCE = 1e-4  # cm/s; m / ||W0|| is 1 up to float32 rounding

# rank = LoRA rank // rank_divisor; learning_rate None = LoRA's (L.LEARNING_RATE).
SETTINGS = {
    "matched": dict(tag="", rank_divisor=1, learning_rate=None,
                    source="rank, epochs and learning rate of task 4.4 (LoRA's choice on "
                           "training-split ON sessions); no DoRA-specific selection"),
    "paper": dict(tag="_paper", rank_divisor=2, learning_rate=5e-4,
                  source="DoRA authors' advice applied to the task 4.4 configuration: half "
                         "the LoRA rank and a lower learning rate (5e-4 is this project's "
                         "reading of 'slightly lower'; the paper gives no value); LoRA's "
                         "epochs; no DoRA-specific selection"),
}


def names(setting, arm):
    """Method labels and file names of one (setting, arm) run."""
    tag = SETTINGS[setting]["tag"]
    arm_tag = "" if arm == "recorded" else f"_{arm}"
    stem = f"task4_5_eegnet_dora{tag}{arm_tag}"
    curves = f"eegnet_dora{tag}{arm_tag}_test"
    return dict(variant=L.ARMS[arm]["variant"],
                method=f"eegnet_dora{tag}", ensemble=f"eegnet_dora{tag}_ensemble",
                part=stem + ".part{index}of{count}.csv", csv=stem + ".csv",
                summary=f"task4_5{tag}{arm_tag}_summary.csv",
                curves_part=curves + ".part{index}of{count}.jsonl", curves=curves + ".jsonl",
                checkpoint_prefix=stem, config=f"task4_5_dora{tag}_config.json")


BUNDLE_FILES = (
    "task4/task4_5_eegnet_dora.py",
    "task4/task4_4_eegnet_lora.py",
    "task4_results/task4_4_lora_choice.json",
    "task4_results/task4_4_summary.csv",
    "task4_results/task4_4_amp10_summary.csv",
    "task4_results/task4_4_eegnet_lora.csv",
    "task4_results/task4_4_eegnet_lora_amp10.csv",
)


def run_bundle(args):
    missing = [name for name in BUNDLE_FILES if not os.path.isfile(os.path.join(PROJECT_ROOT, name))]
    if missing:
        print("missing:", missing)
        sys.exit(1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BUNDLE_FILES:
            archive.write(os.path.join(PROJECT_ROOT, name), f"{L.BUNDLE_ROOT}/{name}")
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB, {len(BUNDLE_FILES)} files)")


# ---------------------------------------------------------------------------
# 2. DoRA on the LoRA configuration
# ---------------------------------------------------------------------------


def adapter_config(model, rank, use_dora=True):
    """The task 4.4 LoraConfig (targets, alpha, dropout, bias) with DoRA switched on."""
    return dataclasses.replace(L.lora_config(model, rank), use_dora=use_dora)


def wrap(model, rank, use_dora=True):
    """PEFT adapter around `model` (modified in place); only lora_* weights train.

    With DoRA these are lora_A, lora_B and lora_magnitude_vector.
    """
    from peft import get_peft_model

    peft_model = get_peft_model(model, adapter_config(model, rank, use_dora))
    trainable = [name for name, p in peft_model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise RuntimeError(f"unexpected trainable parameters: {trainable}")
    if use_dora and not any("lora_magnitude_vector" in name for name in trainable):
        raise RuntimeError("DoRA magnitude vectors are not trainable; check the PEFT version")
    return peft_model


def adapt(U, base_model, rank, seed, calibration, epochs, use_dora=True, learning_rate=None):
    """The task 4.4 `adapt` loop with a DoRA adapter. `check` asserts that with
    use_dora=False and LoRA's learning rate it gives the losses of the LoRA script's loop."""
    import torch

    torch.manual_seed(seed)
    model = wrap(copy.deepcopy(base_model), rank, use_dora)
    model.to(U.select_device())
    features, targets, valid_bins = calibration
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=learning_rate or L.LEARNING_RATE)
    losses = []
    for _ in range(epochs):
        L.set_adaptation_mode(model)
        loss = U.masked_mse(model(features), targets, valid_bins)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, losses


def output_dirs(U, args):
    if args.out_root:
        results = os.path.join(args.out_root, "task4_results")
        logs = os.path.join(args.out_root, "training_logs")
        checkpoints = os.path.join(args.out_root, "checkpoints", "dora")
    else:
        results, logs = U.TASK4_RESULTS, U.TRAINING_LOG_DIR
        checkpoints = os.path.join(U.CHECKPOINT_DIR, "dora")
    if args.smoke:
        results, logs, checkpoints = (os.path.join(path, SMOKE_FOLDER)
                                      for path in (results, logs, checkpoints))
    for path in (results, logs, checkpoints):
        os.makedirs(path, exist_ok=True)
    return results, logs, checkpoints


def lora_results_file(U, args, name):
    """A task 4.4 output: from --out-root if it is there, else from the repository."""
    folders = [U.TASK4_RESULTS]
    if getattr(args, "out_root", None):
        folders.insert(0, os.path.join(args.out_root, "task4_results"))
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def lora_setting(U, args):
    """(rank, epochs) that task 4.4 chose on the training sessions."""
    path = lora_results_file(U, args, L.CHOICE_JSON)
    if path is None:
        raise FileNotFoundError(f"{L.CHOICE_JSON} not found; DoRA reuses the LoRA choice")
    with open(path) as handle:
        choice = json.load(handle)
    assert choice["lora_alpha"] == L.ALPHA_PER_RANK * choice["rank"]
    assert choice["learning_rate"] == L.LEARNING_RATE
    epochs = max(L.SMOKE_EPOCH_GRID) if getattr(args, "smoke", False) else choice["epochs"]
    return int(choice["rank"]), int(epochs)


def resolve_setting(U, args, setting=None):
    """(rank, epochs, learning rate) of a DoRA setting, derived from the LoRA choice."""
    spec = SETTINGS[setting or args.setting]
    lora_rank, epochs = lora_setting(U, args)
    rank = max(1, lora_rank // spec["rank_divisor"])
    return rank, epochs, spec["learning_rate"] or L.LEARNING_RATE


# ---------------------------------------------------------------------------
# 3. check
# ---------------------------------------------------------------------------


def run_check(args):
    import peft
    import torch

    U = L.load_utils()
    rank, epochs = lora_setting(U, args)
    print(f"torch {torch.__version__} | peft {peft.__version__} | device {U.select_device()} | "
          f"LoRA choice: rank {rank}, {epochs} epochs, lr {L.LEARNING_RATE:g}")
    used = {}
    for setting in SETTINGS:
        setting_rank, setting_epochs, setting_lr = resolve_setting(U, args, setting)
        used.setdefault(setting_rank, []).append(setting)
        print(f"setting {setting}: rank {setting_rank}, alpha {L.ALPHA_PER_RANK * setting_rank}, "
              f"{setting_epochs} epochs, lr {setting_lr:g}")

    settings = L.base_settings(U)
    base = L.load_base_model(U, 0, settings)
    print("targets:", L.lora_target_names(base))
    torch.manual_seed(0)
    probe_input = torch.randn(2, 35, 2000)
    with torch.no_grad():
        base_output = base(probe_input)

    for candidate in sorted(set(L.RANKS) | set(used)):
        torch.manual_seed(0)
        lora = L.wrap_with_lora(copy.deepcopy(base), candidate).eval()
        torch.manual_seed(0)
        dora = wrap(copy.deepcopy(base), candidate).eval()
        lora_state = dict(lora.named_parameters())
        magnitudes = sum(p.numel() for name, p in dora.named_parameters()
                         if "lora_magnitude_vector" in name)
        assert L.trainable_count(dora) == L.trainable_count(lora) + magnitudes
        # Same seed, same A: the two methods start from the same low-rank matrices.
        for name, parameter in dora.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                assert torch.equal(parameter, lora_state[name]), f"{name} differs from LoRA"
        with torch.no_grad():
            init_gap = float((dora(probe_input) - base_output).abs().max())
        assert init_gap < INIT_TOLERANCE, f"rank {candidate}: DoRA init moves the output by {init_gap}"

        # Causality with a non-zero update and perturbed magnitudes.
        with torch.no_grad():
            for name, parameter in dora.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(0, 0.5)
                if "lora_magnitude_vector" in name:
                    parameter.mul_(1 + 0.5 * torch.rand_like(parameter))
            silent = torch.zeros(1, 35, 2000)
            perturbed = silent.clone()
            perturbed[:, :, -1] = 50.0
            change = (dora(perturbed) - dora(silent)).abs().sum(dim=(0, 2))
        moved = (change > 1e-6).nonzero().flatten().tolist()
        assert moved == [39], f"rank {candidate}: bins {moved} see the final sample"
        chosen = f"  <- {', '.join(used[candidate])}" if candidate in used else ""
        print(f"rank {candidate}: trainable {L.trainable_count(dora)} = LoRA "
              f"{L.trainable_count(lora)} + {magnitudes} magnitudes | init gap {init_gap:.1e} | "
              f"A, B init equal LoRA | causal{chosen}")

    # This file's loop with use_dora=False must be the LoRA script's loop.
    torch.manual_seed(1)
    device = U.select_device()
    calibration = (torch.randn(5, 35, 2000, device=device), torch.randn(5, 40, 2, device=device),
                   torch.ones(5, 40, dtype=torch.bool, device=device))
    _, reference = L.adapt(U, base, rank, 0, calibration, 5)
    _, ours = adapt(U, base, rank, 0, calibration, 5, use_dora=False)
    assert ours == reference, "the training loop differs from task4_4_eegnet_lora.adapt"
    _, dora_losses = adapt(U, base, rank, 0, calibration, 5)
    assert abs(dora_losses[0] - reference[0]) < 1e-3 * max(1.0, abs(reference[0]))
    print(f"training loop equals the LoRA script's (5 steps); first-step loss LoRA "
          f"{reference[0]:.6f}, DoRA {dora_losses[0]:.6f}; step 5 LoRA {reference[-1]:.6f}, "
          f"DoRA {dora_losses[-1]:.6f}")
    print("check passed")


# ---------------------------------------------------------------------------
# 4. test: the 434 draws with the LoRA rank and epochs
# ---------------------------------------------------------------------------


def run_test(args):
    import torch
    from peft import get_peft_model_state_dict

    U = L.load_utils()
    arm = names(args.setting, args.arm)
    label = f"{args.setting}, {args.arm}"
    paths = L.arm_paths(U, args.arm)
    results_dir, log_dir, checkpoint_dir = output_dirs(U, args)
    shard_index, shard_count = args.shard
    seeds = L.SEEDS[:1] if args.smoke else L.SEEDS
    rank, epochs, learning_rate = resolve_setting(U, args)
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
    finished = L.read_parts(results_dir, arm["part"], "n_bins")
    done = set()
    if finished is not None:
        finished = finished[finished.method == arm["ensemble"]]  # written last for a unit
        done = set(zip(finished.session, finished.k.astype(int), finished.draw.astype(int)))
    todo = L.test_units(U, draws, mine, args.smoke) - done
    print(f"dora test [{label}]: rank {rank}, {epochs} epochs, lr {learning_rate:g} | shard "
          f"{shard_index}/{shard_count} has {len(mine)} sessions | {len(todo)} draws to run | "
          f"device {device}")

    settings = L.base_settings(U)
    base_models = {seed: L.load_base_model(U, seed, settings) for seed in seeds}
    started = time.time()
    finished_count = 0
    for session in mine:
        units = sorted(unit for unit in todo if unit[0] == session)
        if not units:
            continue
        entry = draws["sessions"][session]
        query = U.load_lfp_split(session, "query", paths)
        control = U.same_day_control_lfp_dataset(session)
        assert sorted(entry["query"]) == sorted(U.trials_in_split_part(session, "query"))
        by_trial = L.load_lfp_trials(U, session, entry["pool"], paths)
        L.assert_matches_utils(U, session, entry["pool"], by_trial, paths)
        records = {(k, d): record for k, d, record in U.iter_draws(draws, session)}

        for _, k, draw_index in units:
            if k == 0:
                models = [base_models[seed] for seed in seeds]
            else:
                record = records[(k, draw_index)]
                assert sorted(record["query"]) == sorted(entry["query"])
                calibration = L.to_device(L.stack_trials(by_trial, record["draw"]), device)
                models = []
                for seed in seeds:
                    model, losses = adapt(U, base_models[seed], rank, seed, calibration, epochs,
                                          learning_rate=learning_rate)
                    models.append(model)
                    L.append_jsonl(curves, dict(session=session, k=k, draw=draw_index, seed=seed,
                                                rank=rank, learning_rate=learning_rate,
                                                train_loss=L.rounded(losses)))
                    if k == max(U.CALIBRATION_SIZES):
                        state = {name: tensor.detach().cpu()
                                 for name, tensor in get_peft_model_state_dict(model).items()}
                        torch.save(dict(session=session, k=k, draw=draw_index, seed=seed,
                                        rank=rank, epochs=epochs, use_dora=True,
                                        setting=args.setting, learning_rate=learning_rate,
                                        lora_alpha=L.ALPHA_PER_RANK * rank,
                                        base_checkpoint=f"task4_2_eegnet_seed{seed}",
                                        base_settings=settings, state_dict=state),
                                   os.path.join(checkpoint_dir, f"{arm['checkpoint_prefix']}_"
                                                                f"{session}_k{k}_seed{seed}.pt"))
            rows = [U.score_trial_model(model, session, arm["method"], arm["variant"], seed, query,
                                        control) | dict(k=k, draw=draw_index)
                    for seed, model in zip(seeds, models)]
            rows.append(U.score_ensemble(models, session, arm["ensemble"], arm["variant"], query,
                                         control, seed=U.ENSEMBLE_SEED) | dict(k=k, draw=draw_index))
            L.append_rows(part_csv, rows, L.SCORE_COLUMNS)
            finished_count += 1
        elapsed = time.time() - started
        remaining = (len(todo) - finished_count) * elapsed / max(finished_count, 1)
        print(f"  {session}: {finished_count}/{len(todo)} draws done | {elapsed / 60:.1f} min "
              f"elapsed, ~{remaining / 60:.0f} min left")

    finalize_test(U, args)


def finalize_test(U, args):
    import numpy as np
    import pandas as pd

    arm = names(args.setting, args.arm)
    label = f"{args.setting}, {args.arm}"
    results_dir, log_dir, _ = output_dirs(U, args)
    rank, epochs, learning_rate = resolve_setting(U, args)
    draws = U.load_json(U.DRAWS_PATH)
    sessions = sorted(draws["sessions"])[:1] if args.smoke else sorted(draws["sessions"])
    scores = L.read_parts(results_dir, arm["part"], "n_bins")
    if scores is None:
        print(f"dora test [{label}]: no rows yet")
        return None
    keys = ["method", "session", "k", "draw", "seed"]
    scores = scores.drop_duplicates(keys, keep="last")
    ensemble = scores[scores.method == arm["ensemble"]]
    done = set(zip(ensemble.session, ensemble.k.astype(int), ensemble.draw.astype(int)))
    missing = L.test_units(U, draws, sessions, args.smoke) - done
    if missing:
        print(f"dora test [{label}]: {len(missing)} draws still missing (other shards running?); "
              f"rerun `finalize --setting {args.setting} --arm {args.arm}` once every shard is done")
        return None
    scores = scores.sort_values(keys)
    scores[L.SCORE_COLUMNS].to_csv(os.path.join(results_dir, arm["csv"]), index=False)

    # Same summary as task4_4_summary.csv and task4_3_summary.csv.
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

    records = L.read_jsonl_parts(log_dir, arm["curves_part"])
    with open(os.path.join(log_dir, arm["curves"]), "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    with open(os.path.join(results_dir, arm["config"]), "w") as handle:
        json.dump(dict(method=arm["method"], setting=args.setting, use_dora=True, rank=rank,
                       epochs=epochs, lora_alpha=L.ALPHA_PER_RANK * rank,
                       lora_dropout=L.LORA_DROPOUT, learning_rate=learning_rate,
                       lora_learning_rate=L.LEARNING_RATE, lora_rank=lora_setting(U, args)[0],
                       seeds=list(L.SEEDS),
                       targets="ungrouped Conv2d (temporal, pointwise, classifier)",
                       source=SETTINGS[args.setting]["source"]),
                  handle, indent=1)

    print(summary.round(4).to_string(index=False))
    if args.smoke:
        return summary

    # Against task 4.4 (and the other DoRA setting, if it has run) on the same arm and draws.
    model_names = {arm["method"]: "seed mean", arm["ensemble"]: "ensemble"}
    table = summary.assign(model=summary.method.map(model_names))[["model", "k", "r2", "r2_off"]]
    table = table.rename(columns=dict(r2="r2_dora", r2_off="r2_off_dora"))
    columns = ["model", "k", "r2_dora"]
    lora_summary = lora_results_file(U, args, L.ARMS[args.arm]["summary"])
    if lora_summary:
        lora = pd.read_csv(lora_summary)
        lora["model"] = lora.method.map({L.METHOD: "seed mean", L.ENSEMBLE_METHOD: "ensemble"})
        lora = lora.rename(columns=dict(r2="r2_lora", r2_off="r2_off_lora"))
        table = table.merge(lora[["model", "k", "r2_lora", "r2_off_lora"]], on=["model", "k"])
        table["gain_vs_lora"] = table.r2_dora - table.r2_lora
        columns += ["r2_lora", "gain_vs_lora"]
    for other in SETTINGS:
        other_names = names(other, args.arm)
        other_path = os.path.join(results_dir, other_names["summary"])
        if other != args.setting and os.path.isfile(other_path):
            frame = pd.read_csv(other_path)
            frame["model"] = frame.method.map({other_names["method"]: "seed mean",
                                               other_names["ensemble"]: "ensemble"})
            frame = frame.rename(columns=dict(r2=f"r2_dora_{other}"))
            table = table.merge(frame[["model", "k", f"r2_dora_{other}"]], on=["model", "k"])
            columns.append(f"r2_dora_{other}")
    columns += [name for name in ("r2_off_dora", "r2_off_lora") if name in table]
    if len(columns) > 4:
        print(f"\nDoRA [{label}: rank {rank}, lr {learning_rate:g}, {epochs} epochs] vs LoRA "
              f"[rank {lora_setting(U, args)[0]}, lr {L.LEARNING_RATE:g}, {epochs} epochs], "
              "same draws and seeds:")
        print(table[columns].round(4).to_string(index=False))
    lora_scores = lora_results_file(U, args, L.ARMS[args.arm]["csv"])
    if lora_scores:
        lora = pd.read_csv(lora_scores)
        ours = scores.assign(method=scores.method.map({arm["method"]: L.METHOD,
                                                       arm["ensemble"]: L.ENSEMBLE_METHOD}))
        paired = ours.merge(lora, on=keys, suffixes=("_dora", "_lora"))
        k0_gap = (paired[paired.k == 0].r2_ave_dora - paired[paired.k == 0].r2_ave_lora).abs().max()
        print(f"k = 0 rows vs LoRA's (same base models): max |diff| {k0_gap:.1e}")
        single = paired[(paired.method == L.METHOD) & (paired.k > 0)]
        per_session = (single.groupby(["session", "k"])[["r2_ave_dora", "r2_ave_lora"]].mean()
                       .eval("r2_ave_dora - r2_ave_lora").unstack("k"))
        print("sessions where DoRA beats LoRA (seed mean), by k:",
              (per_session > 0).sum().to_dict(), f"of {len(per_session)}")
    return summary


# ---------------------------------------------------------------------------
# 5. Command line
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    bundle = commands.add_parser("bundle", help="small add-on zip for Colab (no torch needed)")
    bundle.add_argument("--out", required=True, help="zip file to write")

    check = commands.add_parser("check", help="preflight checks")
    check.add_argument("--out-root", help="where the LoRA choice lives, if not in the repository")

    for name in ("test", "finalize"):
        command = commands.add_parser(name)
        command.add_argument("--out-root", help="write outputs here instead of the repository "
                             "(e.g. the Google Drive folder the LoRA run used)")
        command.add_argument("--arm", choices=tuple(L.ARMS), default="recorded",
                             help="test input: the recording, or the 10x semi-synthetic one")
        command.add_argument("--setting", choices=tuple(SETTINGS), default="matched",
                             help="matched: LoRA's rank and learning rate; paper: half the "
                                  "rank and a lower learning rate, as the DoRA authors advise")
        command.add_argument("--smoke", action="store_true",
                             help=f"1 session, 1 seed, 1 draw per k, 2 epochs; outputs in {SMOKE_FOLDER}/")
        if name == "test":
            command.add_argument("--shard", type=L.parse_shard, default=(0, 1),
                                 help="i/N: run every N-th session starting at i")

    args = parser.parse_args()
    if args.command == "bundle":
        run_bundle(args)
    elif args.command == "check":
        run_check(args)
    elif args.command == "test":
        run_test(args)
    else:
        finalize_test(L.load_utils(), args)


if __name__ == "__main__":
    main()
