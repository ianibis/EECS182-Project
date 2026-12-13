"""Check the saved Task 4 models on the sessions that are committed to this repository.

--check  Score the saved EEGNet checkpoints and the saved LoRA and DoRA adapters on the test sessions with
         stimulation that are present, and compare every R² with the one saved from the full-dataset run.
         This repository has two such sessions, one at 3 Hz and one at 20 Hz. Nothing is trained, tuned
         or selected, so this is not a new read of the test days.

Run from the repository root. A CPU is enough (about 90 seconds):
    python task4/task4_repo_data.py --check

What is scored on each session (its query trials, and the same-day session without stimulation):

    EEGNet                         5 seeds and their ensemble        task4_2_eegnet_off.csv
    EEGNet + synthetic frequencies 5 seeds                           task4_2_eegnet_off.csv
    EEGNet on the 10x artifact     5 seeds and their ensemble        task4_4_eegnet_lora_amp10.csv, k = 0
    LoRA, k = 20                   recorded and 10x artifact         task4_4_eegnet_lora[_amp10].csv
    DoRA, k = 20                   2 settings, recorded and 10x      task4_5_eegnet_dora[_paper][_amp10].csv

The adapters for k = 2, 5 and 10 were not saved, so those scores cannot be checked here.
"""

import argparse
import copy
import os

import pandas as pd
import torch
from peft import set_peft_model_state_dict

import task4_4_eegnet_lora as L
import task4_5_eegnet_dora as D

KEYS = ["method", "feature_variant", "session", "k", "draw", "seed"]
SCORES = ["r2_vx", "r2_vy", "r2_off_vx", "r2_off_vy"]
EEGNET_CSV = "task4_2_eegnet_off.csv"
ADAPTED_K = 20  # the only calibration size whose adapters were saved
MAX_DIFFERENCE = L.K0_TOLERANCE  # 0.001, the tolerance of the LoRA script's own k = 0 check
INPUT_NAMES = {"recorded": "recorded", "amp10": "10x artifact"}
DORA_NAMES = {"matched": "DoRA", "paper": "DoRA (paper)"}


def sessions_to_check(U):
    """The test sessions with stimulation that are here, each with its same-day session without."""
    sessions = U.present_sessions(U.sessions_in_split("test", U.STIMULATION_ON))
    if not sessions:
        raise FileNotFoundError(f"No test session with stimulation in {U.LOADER_PATHS.export_dir}")
    controls = sorted({U.same_day_control_session(session) for session in sessions})
    absent = sorted(set(controls) - set(U.present_sessions(controls)))
    if absent:
        raise FileNotFoundError(f"The same-day sessions without stimulation are missing: {absent}")
    return sessions


def load_adapters(U, bases, wrap, folder, prefix, session):
    """The five saved k = 20 adapters of one session, each on a copy of its base checkpoint."""
    models = []
    for seed, base in bases.items():
        path = os.path.join(U.CHECKPOINT_DIR, folder, f"{prefix}_{session}_k{ADAPTED_K}_seed{seed}.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = wrap(copy.deepcopy(base), state["rank"])
        result = set_peft_model_state_dict(model, state["state_dict"])
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError(f"Incomplete adapter: {path}")
        models.append(model.eval())
    return models, state["draw"]


def score(U, model_name, models, session, method, ensemble, arm, k, draw, query, control):
    """One row per seed, and one for the ensemble if it has a method name, as in the saved CSVs."""
    variant = L.ARMS[arm]["variant"]
    rows = [U.score_trial_model(model, session, method, variant, seed, query, control)
            for seed, model in zip(L.SEEDS, models)]
    if ensemble:
        rows.append(U.score_ensemble(models, session, ensemble, variant, query, control))
    return [row | dict(k=k, draw=draw, model=model_name, input=INPUT_NAMES[arm]) for row in rows]


def score_session(U, session, bases, augmented):
    """Every saved model on one session."""
    control = U.same_day_control_lfp_dataset(session)
    queries = {"recorded": U.load_lfp_split(session, "query")}
    if os.path.isfile(os.path.join(U.SEMISYNTHETIC_EXPORT_DIR, f"{session}.h5")):
        queries["amp10"] = U.load_lfp_split(session, "query", U.semisynthetic_paths())
    else:
        print(f"{session}: no 10x recording in {U.SEMISYNTHETIC_EXPORT_DIR}, so its 10x scores are skipped")

    eegnet = list(bases.values())
    rows = score(U, "EEGNet", eegnet, session, U.EEGNET_METHOD, U.EEGNET_ENSEMBLE_METHOD,
                 "recorded", 0, 0, queries["recorded"], control)
    rows += score(U, "EEGNet + synthetic frequencies", augmented, session, U.EEGNET_FREQ_AUGMENTATION, None,
                  "recorded", 0, 0, queries["recorded"], control)
    for arm, query in queries.items():
        if arm == "amp10":  # the unadapted EEGNet on the 10x recording is the k = 0 row of the LoRA run
            rows += score(U, "EEGNet", eegnet, session, L.METHOD, L.ENSEMBLE_METHOD, arm, 0, 0, query, control)
        models, draw = load_adapters(U, bases, L.wrap_with_lora, "lora", L.ARMS[arm]["checkpoint_prefix"], session)
        rows += score(U, "LoRA", models, session, L.METHOD, L.ENSEMBLE_METHOD, arm, ADAPTED_K, draw, query, control)
        for setting in D.SETTINGS:
            names = D.names(setting, arm)
            models, draw = load_adapters(U, bases, D.wrap, "dora", names["checkpoint_prefix"], session)
            rows += score(U, DORA_NAMES[setting], models, session, names["method"], names["ensemble"],
                          arm, ADAPTED_K, draw, query, control)
    return rows


def saved_scores(U):
    """The same rows from the full-dataset runs."""
    files = [EEGNET_CSV] + [arm["csv"] for arm in L.ARMS.values()]
    files += [D.names(setting, arm)["csv"] for setting in D.SETTINGS for arm in L.ARMS]
    tables = [pd.read_csv(os.path.join(U.TASK4_RESULTS, name)).assign(saved_in=name) for name in files]
    return pd.concat(tables)[KEYS + SCORES + ["n_bins", "saved_in"]]


def check():
    U = L.load_utils()
    sessions = sessions_to_check(U)
    print(f"Recordings: {U.LOADER_PATHS.export_dir}\n"
          f"Scoring {', '.join(sessions)} on the {str(U.select_device()).upper()}", flush=True)

    settings = L.base_settings(U)
    bases = {seed: L.load_base_model(U, seed, settings) for seed in L.SEEDS}
    augmented = [U.load_eegnet_checkpoint(f"task4_2_{U.EEGNET_FREQ_AUGMENTATION}_seed{seed}") for seed in L.SEEDS]
    rows = []
    for session in sessions:
        rows += score_session(U, session, bases, augmented)
        print(f"{session} done", flush=True)

    table = pd.DataFrame(rows).merge(saved_scores(U), on=KEYS, how="left", suffixes=("", "_saved"),
                                     validate="one_to_one")
    if table.saved_in.isna().any():
        raise RuntimeError(f"{int(table.saved_in.isna().sum())} scores have no saved counterpart")
    saved = table[[f"{name}_saved" for name in SCORES]].to_numpy()
    table["largest_difference"] = abs(table[SCORES].to_numpy() - saved).max(axis=1)

    path = os.path.join(U.PARTIAL_DIR, "repo_data_check.csv")
    os.makedirs(U.PARTIAL_DIR, exist_ok=True)
    table.to_csv(path, index=False)

    seeds = table[table.seed != U.ENSEMBLE_SEED]
    means = seeds.groupby(["session", "input", "k", "model"], sort=False).r2_ave.mean().unstack("model")
    print("\nVelocity R² on the query trials, averaged over the 5 seeds.")
    total = len(U.sessions_in_split("test", U.STIMULATION_ON))
    if len(sessions) < total:
        print(f"These are {len(sessions)} of the {total} test sessions, so the numbers differ from the averages "
              f"in the paper.")
    print("\n" + means.round(3).to_string(na_rep=""))

    wrong_bins = table[table.n_bins != table.n_bins_saved]
    largest = table.largest_difference.max()
    passed = wrong_bins.empty and largest <= MAX_DIFFERENCE
    if not wrong_bins.empty:
        print(f"\n{len(wrong_bins)} scores use a different number of bins than the saved ones, "
              f"so the recordings differ from the ones the saved scores were made on.")
    print(f"\n{'PASS' if passed else 'FAIL'}: {len(table)} saved-model scores ({len(table) * len(SCORES)} R² values) "
          f"compared with the saved ones. Largest difference {largest:.2g} (allowed {MAX_DIFFERENCE:g}).\n"
          f"Table: {path}")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    raise SystemExit(0 if check() else 1)
