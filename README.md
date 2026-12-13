# Recalibrating a brain decoder under epidural stimulation

Decoding fingertip velocity from motor-cortex LFP while epidural amplitude-modulated
stimulation is on, and recalibrating the decoder from a few labeled trials. The decoders
are ridge regression (with PARRM cleaning and a refit), k-NN, an MLP, a GRU, EEGNet (with
LoRA and DoRA), and in-context transformers.

Target: `Index_vx_cm` and `Index_vy_cm`, in 50 ms bins, 40 bins per trial. The ridge,
k-NN, MLP and GRU decoders read LMP and band-power features of 35 electrodes per bin, with
0.5 to 1 s of history. EEGNet and the transformers read the 1 kHz LFP of the same electrodes.

## Dataset

One rhesus macaque (Butters), one 64-channel array, 70 recording sessions on 26 days
(2025-05-20 to 2025-07-11); 35 of the 64 channels are used for decoding. Every session has
50 rewarded trials in 5 blocks of 10. In stimulation sessions the stimulator runs during
each block and is off during the breaks, so every rewarded trial is entirely
stimulation-on or entirely stimulation-off.

| Condition | Sessions | Rewarded trials |
|---|---:|---:|
| No stimulation | 22 | 1,100 |
| 3 Hz AM (3.5 kHz carrier, 1.75 mA) | 22 | 1,100 |
| 20 Hz AM (3.5 kHz carrier, 1.75 mA) | 26 | 1,300 |
| Total | 70 | 3,500 |

The task is sequential target acquisition: hold a button, wait for the go cue, touch five
targets in a fixed order, collect juice. Two fixed orders are used — `1-9-4-3-7` (36
sessions) and `3-7-6-1-9` (34 sessions); the `sequence` column of
`EECS182_data_manifest.csv` says which. Target codes are phone-keypad positions on a 3 × 3
grid given in screen cm. `docs/DATASET.md` (local only) has the coordinate table, the HDF5
and trial-table layouts, the channel list, and the PARRM and kinematics details.

`EECS182_data_manifest.csv` has one row per session with counts, quality measures and known
problems; `conditions_eACS_AM-kHz_v2.csv` covers all 102 candidate sessions with inclusion
decisions and exclusion reasons. `splits.json` assigns whole days to training (18 days, 42
sessions), validation (3 days, 9 sessions) and test (5 days, 19 sessions).

The full dataset cannot be shared. This repository holds six of the 70 sessions:

| Split | No stimulation | Stimulation |
|---|---|---|
| Training | `250522-095740` | none |
| Validation | `250523-095602` | none |
| Test | `250520-095355`, `250530-102909` | `250520-101021` (3 Hz), `250530-103648` (20 Hz) |

## Results

Test R², averaged over the 14 test sessions with stimulation (7 at 3 Hz, 7 at 20 Hz), on
the 30 query trials of each session. k is the number of labeled calibration trials taken
from the session. Every number can be recomputed from the file in the last column.

| Decoder | k | 3 Hz | 20 Hz | All | Saved in |
|---|---:|---:|---:|---:|---|
| Ridge, on the same-day session without stimulation | – | 0.046 | 0.041 | 0.044 | `task3_results/task3_2_traditional_summary_lmp_bands_lags19.csv` |
| Ridge | 0 | 0.031 | 0.029 | 0.030 | same file |
| Ridge + PARRM | 0 | 0.030 | 0.031 | 0.031 | same file |
| Ridge + PARRM + refit | 20 | 0.056 | 0.080 | 0.068 | same file |
| EEGNet, 5-seed ensemble | 0 | −0.180 | 0.105 | −0.038 | `task4_results/task4_2_eegnet_off.csv` |
| EEGNet + synthetic frequencies, mean of 5 seeds | 0 | 0.025 | 0.040 | 0.033 | same file |
| EEGNet + LoRA, 5-seed ensemble | 20 | 0.054 | 0.148 | 0.101 | `task4_results/task4_4_eegnet_lora.csv` |
| EEGNet + DoRA, 5-seed ensemble | 20 | 0.051 | 0.147 | 0.099 | `task4_results/task4_5_eegnet_dora.csv` |
| Labels-only baseline (no brain signal) | 20 | 0.150 | 0.141 | 0.146 | `task5_results/scores_test.csv` |
| Original transformer, mean of 5 seeds | 20 | 0.173 | 0.210 | 0.191 | same file |
| Transformer + ridge + jitter, 5-seed ensemble | 20 | 0.294 | 0.306 | 0.300 | `task5_results/improve_test_scores.csv` |

Stimulation lowers ridge R² from 0.044 to 0.030. PARRM cleaning alone recovers little of
that, and a refit on 20 labeled trials raises it to 0.068. The transformer ensemble reaches
0.300, but the monkey repeats a fixed reach sequence, so a baseline that averages the
calibration velocities and uses no brain signal already reaches 0.146.

The GRU and MLP results are in `task3_results/gru/` and `task4_results/MLP/`, each with its
own README. The k-NN results are not in the repository.

## Check the saved models on the repository's data

The six committed sessions are enough to confirm that the saved models give the reported
scores on the two test sessions with stimulation. Each command scores saved models,
compares every R² with the value saved from the full experiment, and ends with `PASS` or
`FAIL`. Run them from the repository root:

```bash
git lfs install && git lfs pull        # the PARRM files, needed by the Task 5 check
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python task3/task3_repo_data.py --check
.venv/bin/python task4/task4_repo_data.py --check
.venv/bin/python task5/task5_repo_data.py --check
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

| Command | Saved models it checks | Scores compared | Time on a CPU | Details |
|---|---|---:|---|---|
| `task3/task3_repo_data.py --check` | Ridge decoder and its refits on k = 2, 5, 10, 20 trials | 88 | 15 s | [task3/task3_README.md](task3/task3_README.md) |
| `task4/task4_repo_data.py --check` | EEGNet checkpoints, LoRA and DoRA adapters at k = 20 | 106 | 90 s | [task4/README.md](task4/README.md) |
| `task5/task5_repo_data.py --check` | The three transformers and the labels-only baseline | 680 | 3 to 4 min | [task5/README.md](task5/README.md) |

The checks write their comparison tables to `data/task*_partial/`, which Git ignores, so the
committed results are never overwritten.

What the six sessions cannot show:

- **The averages in the table above.** They use 14 test sessions.
- **Retraining.** The models were trained on 13 or 14 sessions without stimulation, and the
  repository has one.
- **Model selection.** The ridge penalties, the LoRA rank and epochs, and the transformer
  checkpoints were chosen on training and validation sessions that are not in the repository.
- **LoRA and DoRA at k = 2, 5 and 10.** Only the k = 20 adapters were saved.
- **The GRU, MLP and k-NN decoders.** The GRU and MLP weights are not in the repository, and
  k-NN needs every training session.

## Run on the full dataset

Everything else needs all 70 sessions: training, the Task 4 notebooks, the Kaggle scripts
and the other Task 3 scripts stop at the first session they cannot find. Set
`TASK3_DATA_ROOT` to the folder that holds the full dataset. Tasks 3, 4 and 5 all read it:

```bash
export TASK3_DATA_ROOT="/path/to/full/dataset"
.venv/bin/python task3/task3_1_ridge.py          # Task 3: see task3/task3_README.md
.venv/bin/python task5/task5_data.py             # Task 5: build the trial cache, see task5/README.md
.venv/bin/pip install jupyterlab && .venv/bin/jupyter lab task4/   # Task 4: see task4/README.md
```

With the full dataset, the Task 3 and Task 4 `--check` commands above score all 14 test
sessions.

The 10× semi-synthetic recordings (`recorded + 9 × measured PARRM artifact`) are built by
[semisynthetic/EECS182_make_semisynthetic_h5.py](semisynthetic/EECS182_make_semisynthetic_h5.py)
and explained in [semisynthetic/semi_synthetic_README.md](semisynthetic/semi_synthetic_README.md).
They are not the synthetic 3/20 Hz frequencies injected to augment task 4.2 training.

## Layout

Results live in one folder per task: `task3_results/`, `task4_results/`,
`task5_results/`. Recordings and cached features live under `data/`. The full dataset
(about 15 GB) is not committed; the six sessions listed above, the saved model weights and
the READMEs are.

```text
task3/                          ridge, XGBoost, PARRM, StiF and GRU (task 3)
  task3_repo_data.py            check of the saved ridge decoder on this repository's data
task3_results/                  task 3 result CSVs, ridge decoder weights, GRU outputs
task4/                          calibration draws, EEGNet, LoRA, DoRA, PARRM ridge (task 4)
  utils.py                      shared data, metrics, training, decoders, draws
  task4_1_draws.ipynb           4.1 calibration draws
  task4_2_eegnet.ipynb          4.2 braindecode EEGNet regression decoder
  task4_3_parrm_ridge.ipynb     4.3 PARRM then ridge refit on each draw
  task4_4_eegnet_lora.py        4.4 LoRA recalibration of EEGNet
  task4_5_eegnet_dora.py        4.5 DoRA recalibration of EEGNet
  task4_repo_data.py            check of the saved EEGNet, LoRA and DoRA models on this repository's data
  checkpoints/                  EEGNet checkpoints, LoRA and DoRA adapters
  MLP/                          task 4 MLP decoder
task4_results/                  task 4 result CSVs, draws, sweeps
task5/                          in-context transformers (task 5)
  task5_repo_data.py            check of the saved transformers on this repository's data
task5_results/                  task 5 result CSVs
figures/                        scripts for the main paper figures
EECS182_NHP_data_loader.py      session, LFP and kinematics reader
EECS182_NHP_features.py         LMP and band-power features
EECS182_data_manifest.csv       70 rows, one per session
conditions_eACS_AM-kHz_v2.csv   102 candidate sessions with inclusion decisions
splits.json                     train / val / test days, calibration subsets
semisynthetic/                  10x artifact-amplified recordings generator and notes
scripts/                        figures, diagrams and parameter sweeps
kaggle/                         Kaggle training and kernel bundles
data/                           recordings, features, task 5 checkpoints and predictions
reports/                        local only: writeups, figures, HTML reports
docs/                           local only: proposal, spec, dataset, notes
```

Data layout, all under `data/`:

```text
export_outputs/h5_export_outputs/              <session>.h5, continuous LFP
export_outputs/trials/                         <session>_trials.csv
parrm_outputs/parrm_h5/                        PARRM-cleaned LFP and artifact (Git LFS)
parrm_outputs/parrm_h5/template_library.h5     PARRM templates
semisynthetic/parrm_amp10/h5_export_outputs/   10x artifact recordings
features/<variant>/                            precomputed features per session
kinematics_v3/bins50ms/                        50 ms kinematics
task5_runs/                                    task 5 checkpoints and run logs
task5_predictions/                             task 5 per-trial predictions
```

## Reports and docs (local only)

The writeups and figures are not part of this repository, so the paths below only resolve
on a machine that has them. `scripts/` regenerates the figures from `data/` and the
`task*_results/` folders.

```text
reports/baselines/index.html            every baseline on one page, with figures
reports/model_diagram.html              what goes in and what comes out, from a real trial
reports/model_architectures.html        per-baseline architecture, validation animation, sweeps

docs/proposal.md                        project proposal
docs/project-spec.md                    scope and method
docs/DATASET.md                         dataset handout: sessions, task, file formats
docs/baselines.md                       baseline design decisions
docs/baseline-results.md                full result tables
docs/task3-notes.md                     task 3 analysis
docs/file-map.md                        where every file came from
```
