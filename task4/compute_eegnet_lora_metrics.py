"""Recover Pearson r and RMSE for the original EEGNet-LoRA test runs.

No base-model training or hyperparameter selection. Reuse the saved k=20
adapters; k=2,5,10 adapters were not saved and must be reproduced.
Outputs native-mask metrics separately from matched/common-mask results.
"""
import argparse
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import set_peft_model_state_dict

import task4_4_eegnet_lora as L

KS = (0, 2, 5, 10, 20)
KEY = ["method", "session", "k", "draw", "seed"]
METRICS = ("r2", "pearson_r", "rmse_cm_s")
FIELDS = [f"{m}_{axis}" for m in METRICS for axis in ("vx", "vy", "mean")]


def metrics(U, actual, predicted, valid):
    y = np.asarray(actual[valid], dtype=np.float64)
    p = np.asarray(predicted[valid], dtype=np.float64)
    if len(y) < 2 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid prediction/target bins")
    r2 = U.r2_per_target(y, p)
    r = np.array([np.corrcoef(y[:, i], p[:, i])[0, 1]
                  if np.std(y[:, i]) > 0 and np.std(p[:, i]) > 0 else np.nan
                  for i in range(2)])
    rmse = np.sqrt(np.mean((p-y)**2, axis=0))
    result = {}
    for name, values in zip(METRICS, (r2, r, rmse)):
        result.update({f"{name}_vx": values[0], f"{name}_vy": values[1],
                       f"{name}_mean": np.mean(values)})
    return result


def load_adapter(U, base, arm, session, seed, rank, epochs, draw):
    import copy

    path = Path(U.CHECKPOINT_DIR) / "lora" / (
        f"{L.ARMS[arm]['checkpoint_prefix']}_{session}_k20_seed{seed}.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(session=session, k=20, seed=seed, draw=draw,
                    rank=rank, epochs=epochs)
    for key, value in expected.items():
        if state[key] != value:
            raise ValueError(f"{path}: {key} differs from expected {value}")
    model = L.wrap_with_lora(copy.deepcopy(base), rank)
    result = set_peft_model_state_dict(model, state["state_dict"])
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise ValueError(f"Incomplete adapter load: {path}")
    return model.eval()


def summarize(table):
    # Equal weight per session, average draws/seeds first. Cluster bootstrap
    # over the same-day OFF references, as in the principal comparison.
    rows = []
    for (arm, method, split), group in table.groupby(["arm", "method", "split"]):
        for freq in ("pooled", 3, 20):
            d = group if freq == "pooled" else group[group.am_freq.eq(freq)]
            for k, g in d.groupby("k"):
                per_session = g.groupby(["session", "off_reference"])[FIELDS].mean()
                days = per_session.index.get_level_values("off_reference").unique()
                rng = np.random.default_rng(18203)
                choices = rng.integers(len(days), size=(10000, len(days)))
                for field in FIELDS:
                    # Undefined Pearson r is not zero; report unavailable values.
                    v = per_session[field]
                    if g[field].isna().any():
                        point = lo = hi = np.nan
                    else:
                        by_day = v.groupby(level="off_reference")
                        sums = by_day.sum().reindex(days).to_numpy()
                        counts = by_day.size().reindex(days).to_numpy()
                        boot = sums[choices].sum(1) / counts[choices].sum(1)
                        point = v.mean()
                        lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append(dict(arm=arm, method=method, split=split,
                                     frequency_hz=freq, k=k, metric=field,
                                     value=point, ci_low=lo, ci_high=hi,
                                     n_sessions=len(per_session), n_days=len(days),
                                     mask="native", n_boot=10000, bootstrap_seed=18203))
    return pd.DataFrame(rows)


def configure_data_paths(U, root, amp10_dir=None):
    """Use external recordings without modifying shared Task 4 or Task 3 code."""
    if root is not None:
        root = Path(root).expanduser().resolve()
        candidates = [
            root,
            root / "data",
        ]
        base = next((p for p in candidates if (p / "export_outputs/h5_export_outputs").is_dir()), None)
        if base is not None:
            export_dir = base / "export_outputs/h5_export_outputs"
            trial_dir = base / "export_outputs/trials"
            kin_dir = base / "kinematics_v3/bins50ms"
        else:
            base = next((p for p in candidates if (p / "exports/export_h5_LFPs").is_dir()), None)
            if base is None:
                raise FileNotFoundError(f"No recorded export directory under {root}")
            export_dir = base / "exports/export_h5_LFPs"
            trial_dir = base / "exports/export_trials"
            kin_dir = base / "kinematics_bins50ms/bins50ms"
        for p in (export_dir, trial_dir, kin_dir):
            if not p.is_dir():
                raise FileNotFoundError(f"Required data directory missing: {p}")
        U.LOADER_PATHS = U.lab_loader.Paths(root=str(base), export_dir=str(export_dir),
                                             trial_dir=str(trial_dir), kin_dir=str(kin_dir))
        if amp10_dir is None:
            options = [p / suffix for p in (base, root)
                       for suffix in ("semisynthetic/parrm_amp10/h5_export_outputs",
                                      "semi_synthetic/parrm_amp10/h5_export_outputs")]
            amp10_dir = next((p for p in options if p.is_dir()), options[0])
    if amp10_dir is not None:
        U.SEMISYNTHETIC_EXPORT_DIR = str(Path(amp10_dir).expanduser().resolve())
    print(f"Recorded H5: {U.LOADER_PATHS.export_dir}", flush=True)
    print(f"Trials: {U.LOADER_PATHS.trial_dir}", flush=True)
    print(f"Kinematics: {U.LOADER_PATHS.kin_dir}", flush=True)
    print(f"10x H5: {U.SEMISYNTHETIC_EXPORT_DIR}", flush=True)


def metric_arm_paths(U, arm):
    if arm == "recorded":
        return U.LOADER_PATHS
    if not Path(U.SEMISYNTHETIC_EXPORT_DIR).is_dir():
        raise FileNotFoundError(f"No 10x recordings at {U.SEMISYNTHETIC_EXPORT_DIR}")
    return replace(U.LOADER_PATHS, export_dir=U.SEMISYNTHETIC_EXPORT_DIR)


def run_arm(U, arm, out, tolerance, check_k20=False):
    paths = metric_arm_paths(U, arm)
    rank, epochs = L.load_choice(U.TASK4_RESULTS, False)
    draws = U.load_json(U.DRAWS_PATH)
    settings = L.base_settings(U)
    bases = {seed: L.load_base_model(U, seed, settings) for seed in L.SEEDS}
    archived = pd.read_csv(Path(U.TASK4_RESULTS) / L.ARMS[arm]["csv"])
    if archived.duplicated(KEY).any():
        raise ValueError("Duplicate archived keys")
    archived = archived.set_index(KEY)
    partial = out / f"task4_4_metrics_{arm}.partial.csv"
    output = out / f"task4_4_metrics_{arm}.csv"
    if output.exists() and not check_k20:
        existing = pd.read_csv(output)
        if set(existing[existing.split.eq("query")][KEY].itertuples(index=False, name=None)) != set(archived.index):
            raise ValueError(f"Incomplete existing output: {output}")
        return existing
    saved = pd.read_csv(partial) if partial.exists() and not check_k20 else pd.DataFrame()
    done = set()
    if not saved.empty:
        done = set(saved[saved.split.eq("query") & saved.method.eq(L.ENSEMBLE_METHOD)]
                   [["session", "k", "draw"]].itertuples(index=False, name=None))
    for session, entry in sorted(draws["sessions"].items()):
        units = sorted(L.test_units(U, draws, [session], False) - done)
        if check_k20:
            units = [unit for unit in units if unit[1] == 20]
        if not units:
            continue
        query = U.load_lfp_split(session, "query", paths)
        control = U.same_day_control_lfp_dataset(session)
        by_trial = L.load_lfp_trials(U, session, entry["pool"], paths)
        L.assert_matches_utils(U, session, entry["pool"], by_trial, paths)
        records = {(k, d): record for k, d, record in U.iter_draws(draws, session)}
        off_reference = U.same_day_control_session(session)
        for _, k, draw in units:
            models = []
            if k == 0:
                models = list(bases.values())
            elif k == 20:
                models = [load_adapter(U, base, arm, session, seed, rank, epochs, draw)
                          for seed, base in bases.items()]
            else:
                calibration = L.to_device(L.stack_trials(by_trial, records[k, draw]["draw"]),
                                          U.select_device())
                models = [L.adapt(U, base, rank, seed, calibration, epochs)[0]
                          for seed, base in bases.items()]
            results = []
            for split, dataset in (("query", query), ("off", control)):
                predictions = [U.predict_trial_bins(model, dataset) for model in models]
                for seed, prediction in zip((*L.SEEDS, U.ENSEMBLE_SEED),
                                            (*predictions, np.mean(predictions, axis=0))):
                    method = L.ENSEMBLE_METHOD if seed == U.ENSEMBLE_SEED else L.METHOD
                    ref = archived.loc[(method, session, k, draw, seed)]
                    valid = dataset["valid_bins"]
                    values = metrics(U, dataset["targets"], prediction, valid)
                    prefix = "r2" if split == "query" else "r2_off"
                    delta = max(abs(values["r2_" + a] - ref[prefix + "_" + a])
                                for a in ("vx", "vy"))
                    if check_k20:
                        print(f"{arm} {session} k={k} draw={draw} seed={seed} {split}: "
                              f"max component R2 difference={delta:.8g}", flush=True)
                    if not np.isfinite(delta) or (delta > tolerance and not check_k20):
                        raise RuntimeError(f"{arm} {session} k={k} draw={draw} seed={seed} "
                                           f"{split}: archived R2 mismatch ({delta:.6g}); "
                                           "use original environment or explicitly review tolerance")
                    if split == "query" and int(valid.sum()) != int(ref.n_bins):
                        raise RuntimeError("Archived valid-bin count mismatch")
                    results.append(dict(method=method, session=session, k=k, draw=draw,
                                        seed=seed, arm=arm, split=split, am_freq=ref.am_freq,
                                        off_reference=off_reference, n_bins=int(valid.sum()),
                                        archived_r2_max_abs_diff=delta, mask="native", **values))
            frame = pd.DataFrame(results)
            if check_k20:
                print(f"Saved-adapter check: max component R2 difference "
                      f"{frame.archived_r2_max_abs_diff.max():.8g} "
                      f"(tolerance {tolerance:g}); no output files written", flush=True)
                return frame
            frame.to_csv(partial, mode="a", header=not partial.exists(), index=False)
            print(f"{arm}: {session} k={k} draw={draw}", flush=True)
    table = pd.read_csv(partial)
    if table.duplicated([*KEY, "split"]).any():
        raise ValueError(f"Duplicate rows in {partial}; inspect before resuming")
    for split in ("query", "off"):
        if set(table[table.split.eq(split)][KEY].itertuples(index=False, name=None)) != set(archived.index):
            raise ValueError(f"Incomplete {split} metrics")
    partial.replace(output)
    return table


def recover_archived_metrics(U, arm, tolerance):
    """Recover archived R2/RMSE at every k and Pearson r from saved models only."""
    paths = metric_arm_paths(U, arm)
    rank, epochs = L.load_choice(U.TASK4_RESULTS, False)
    draws = U.load_json(U.DRAWS_PATH)
    settings = L.base_settings(U)
    bases = {seed: L.load_base_model(U, seed, settings) for seed in L.SEEDS}
    archived = pd.read_csv(Path(U.TASK4_RESULTS) / L.ARMS[arm]["csv"])
    if archived.duplicated(KEY).any():
        raise ValueError("Duplicate archived keys")
    rows = []
    for session, group in archived.groupby("session"):
        query = U.load_lfp_split(session, "query", paths)
        control = U.same_day_control_lfp_dataset(session)
        off_reference = U.same_day_control_session(session)
        # Cache predictions for the only calibration sizes with saved weights.
        recovered = {}
        for k in (0, 20):
            draws_at_k = group.loc[group.k.eq(k), "draw"].unique()
            if len(draws_at_k) != 1:
                raise ValueError(f"Expected one saved draw: {session} k={k}")
            draw = int(draws_at_k[0])
            models = list(bases.values()) if k == 0 else [
                load_adapter(U, base, arm, session, seed, rank, epochs, draw)
                for seed, base in bases.items()]
            for split, dataset in (("query", query), ("off", control)):
                predictions = [U.predict_trial_bins(model, dataset) for model in models]
                for seed, prediction in zip((*L.SEEDS, U.ENSEMBLE_SEED),
                                            (*predictions, np.mean(predictions, axis=0))):
                    recovered[k, draw, split, seed] = metrics(
                        U, dataset["targets"], prediction, dataset["valid_bins"])
        for split, dataset in (("query", query), ("off", control)):
            valid = dataset["valid_bins"]
            y = np.asarray(dataset["targets"][valid], dtype=np.float64)
            if len(y) < 2 or not np.isfinite(y).all():
                raise ValueError(f"Invalid targets: {session} {split}")
            var = np.var(y, axis=0, ddof=0)
            if np.any(var <= 0):
                raise ValueError(f"Constant velocity target: {session} {split}")
            prefix = "r2" if split == "query" else "r2_off"
            for ref in group.itertuples(index=False):
                if split == "query" and len(y) != ref.n_bins:
                    raise RuntimeError(f"Archived valid-bin count mismatch: {session}")
                r2 = np.array([getattr(ref, prefix + "_vx"), getattr(ref, prefix + "_vy")])
                if not np.isfinite(r2).all() or np.any(r2 > 1):
                    raise ValueError(f"Invalid archived R2: {session}")
                rmse = np.sqrt((1-r2)*var)
                check = recovered.get((ref.k, ref.draw, split, ref.seed))
                delta = np.nan
                r = np.full(2, np.nan)
                if check is not None:
                    delta = max(abs(check["r2_vx"]-r2[0]), abs(check["r2_vy"]-r2[1]))
                    if not np.isfinite(delta) or delta > tolerance:
                        raise RuntimeError(f"Saved model R2 mismatch: {arm} {session} "
                                           f"k={ref.k} seed={ref.seed} {split}: {delta:.8g}")
                    r = np.array([check["pearson_r_vx"], check["pearson_r_vy"]])
                values = {}
                for name, a in zip(METRICS, (r2, r, rmse)):
                    values.update({f"{name}_vx": a[0], f"{name}_vy": a[1],
                                   f"{name}_mean": np.mean(a)})
                rows.append(dict(method=ref.method, session=session, k=ref.k, draw=ref.draw,
                                 seed=ref.seed, arm=arm, split=split, am_freq=ref.am_freq,
                                 off_reference=off_reference, n_bins=len(y),
                                 archived_r2_max_abs_diff=delta, mask="native",
                                 r2_source="archived", rmse_source="archived_r2_and_target_variance",
                                 pearson_r_source="saved_weights" if check is not None else "unavailable",
                                 **values))
        print(f"{arm}: {session} archived RMSE and saved-model Pearson r", flush=True)
    table = pd.DataFrame(rows)
    if len(table) != 2 * len(archived) or table.duplicated([*KEY, "split"]).any():
        raise ValueError("Incomplete or duplicate metric rows")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("both", "recorded", "amp10"), default="both")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("TASK3_DATA_ROOT"),
                        help="External data root (defaults to TASK3_DATA_ROOT when set)")
    parser.add_argument("--amp10-dir", type=Path, help="Override 10x H5 export directory")
    parser.add_argument("--r2-tolerance", type=float, default=1e-3)
    parser.add_argument("--check-k20", action="store_true",
                        help="Check saved adapters for the first session only; write no results")
    parser.add_argument("--archived-only", action="store_true",
                        help="All archived R2/RMSE; Pearson r at k=0,20 only; no adaptation")
    args = parser.parse_args()
    if args.archived_only and args.check_k20:
        parser.error("Choose --archived-only or --check-k20")
    U = L.load_utils()
    configure_data_paths(U, args.data_root, args.amp10_dir)
    out = args.output_dir or Path(U.TASK4_RESULTS)
    if args.archived_only:
        out = out / "archived_only"
    out.mkdir(parents=True, exist_ok=True)
    arms = tuple(L.ARMS) if args.arm == "both" else (args.arm,)
    for arm in arms:
        if args.archived_only:
            table = recover_archived_metrics(U, arm, args.r2_tolerance)
            table.to_csv(out / f"task4_4_metrics_{arm}.csv", index=False)
        else:
            table = run_arm(U, arm, out, args.r2_tolerance, args.check_k20)
        if args.check_k20:
            continue
        summarize(table).to_csv(out / f"task4_4_metrics_{arm}_summary.csv", index=False)


if __name__ == "__main__":
    main()
