# Task 4

Self-contained directory containing shared utilities, three sub-task notebooks, the LoRA and DoRA scripts, and output folders (`checkpoints/`, `training_logs/`); CSVs land in the
repository-level `task4_results/`.

```text
task4/
  README.md                         documentation
  utils.py                          loaders, metrics, training loop, sampler, statistics
  task4_1_draws.ipynb               4.1 calibration draws
  task4_2_eegnet.ipynb              4.2 EEGNet decoder; MLP/GRU/EEGNet definitions
  task4_3_parrm_ridge.ipynb         4.3 PARRM + ridge refit; ridge/kNN definitions
  task4_4_eegnet_lora.py            4.4 LoRA recalibration of the 4.2 EEGNet
  task4_5_eegnet_dora.py            4.5 DoRA recalibration, with the LoRA configuration
  compute_eegnet_lora_metrics.py    Pearson r and RMSE of the LoRA runs
  task4_repo_data.py                check of the saved EEGNet, LoRA and DoRA models on this repository's data
  checkpoints/                      EEGNet checkpoints (5 seeds, plain and synthetic frequencies), LoRA and DoRA adapters (k = 20)
  training_logs/                    training curves of EEGNet, LoRA and DoRA
  MLP/                              the MLP decoder (own README)
```

Model classes (`MLPRegressor`, `GRURegressor`, `CausalEEGNet` in 4.2; `RidgeRegressor`, `KNNRegressor` in 4.3) are defined in notebook cells tagged `MODELS:`. `utils.py` executes these cells so downstream scripts (`kaggle/train_task4_2.py`, `kaggle/train_gru.py`, figure scripts) import directly from `utils`.

## Check the saved models on the repository's data

The full dataset cannot be shared, so this repository holds six of the 70 sessions. One command scores the saved EEGNet checkpoints and the saved LoRA and DoRA adapters on the two test sessions with stimulation that are here, `Butters-250520-101021` (3 Hz) and `Butters-250530-103648` (20 Hz). It compares every R² with the value saved from the full experiment and ends with `PASS` or `FAIL`. Run it from the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python task4/task4_repo_data.py --check
```

On a CPU it takes about 90 seconds, and all 106 scores (424 R² values) match the saved ones to within 2 × 10⁻⁶. The comparison table goes to `data/task4_partial/`, which Git ignores, so the committed results are never overwritten.

| Model | What is checked on each session |
|---|---|
| EEGNet (4.2) | 5 seeds and their ensemble, on the recorded and the 10× recording |
| EEGNet with synthetic frequencies (4.2.6) | 5 seeds, on the recorded recording |
| LoRA (4.4), k = 20 | the 5 saved adapters and their ensemble, on the recorded and the 10× recording |
| DoRA (4.5), k = 20 | the same, for the matched and the paper setting |

- **Can:** confirm that the saved models give the reported scores on these two sessions.
- **Cannot:** reproduce the paper's averages, which use 14 test sessions, or retrain the models. EEGNet was trained on 14 sessions without stimulation and the repository has one. The LoRA rank and epochs were chosen on 28 training sessions with stimulation and the repository has none.
- **The scores at k = 2, 5 and 10 cannot be checked.** Only the k = 20 adapters were saved. `compute_eegnet_lora_metrics.py` re-runs the adaptation and compares it with the saved scores, but the result depends on the environment: on a CPU with PyTorch 2.15 and PEFT 0.22, the first re-adapted score (k = 2) differed from the saved one by 0.019 in R². The saved runs used a Colab L4 GPU, and their library versions were not recorded.

`utils.py` looks for the recordings in the same order as Task 5: `TASK3_DATA_ROOT` if it is set (the full dataset, for example the Box folder), then `data/exports/` (a local copy of the full dataset in the older folder layout), then `data/export_outputs/` (the six committed sessions). With the full dataset, the same command checks all 14 test sessions.

## Setup & Execution on the full dataset

Everything in this section needs the full dataset: the notebooks and the training scripts read every training and test session, and stop at the first one they cannot find. Run from the repository root (`utils.py` resolves paths relative to the root). JupyterLab is not in `requirements.txt`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt jupyterlab
export TASK3_DATA_ROOT="/path/to/full/dataset"
.venv/bin/jupyter lab task4/
```

To regenerate the 10x semi-synthetic evaluation HDF5 files:

```bash
.venv/bin/python semisynthetic/EECS182_make_semisynthetic_h5.py --root data --split val-test --h5-only
```

To run the GRU sweep and 5-seed ensemble (requires `data/features/export_none/`):

```bash
python kaggle/train_gru.py
```

LoRA and DoRA were run on a Colab GPU; the commands are in the docstrings of `task4_4_eegnet_lora.py` and `task4_5_eegnet_dora.py`. Each script has a `check` subcommand that tests its setup before a run.

## Data Layout & Inputs

- **Cached features:** `(n_bins, 2800)` per 50 ms bin (`35 channels × 8 features × 10 lags`) or `(n_trials, 40, 2800)` per trial. Used by Ridge, kNN, MLP (bin-level), and GRU (40-step sequence).
- **LFP:** `(n_trials, 35, 2000)` per trial (`35 channels × 2000 samples` at 1 kHz). Used by CausalEEGNet.
- **Targets:** `(n_bins, 2)` or `(n_trials, 40, 2)` representing `(Index_vx, Index_vy)`.
- **Sessions:** `STIMULATION_ON` sessions pair with same-day `STIMULATION_OFF` control sessions via `splits.json` (`off_reference`), scored under `r2_off_*`.

| Input | Source | Usage |
|---|---|---|
| Recorded | `data/export_outputs/h5_export_outputs/` | 4.2, 4.3, GRU baseline |
| PARRM-cleaned | `data/features/parrm_none/` | 4.3, 4.2.10 evaluation |
| Semi-synthetic 10x | `data/semisynthetic/parrm_amp10/h5_export_outputs/` (two committed sessions) or `data/semi_synthetic/…` (generated locally); `lfp + 9 × parrm_artifact` | 4.2.10 evaluation, LoRA and DoRA 10× arm |
| Synthetic frequency augmentation | `utils.add_synthetic_frequencies` (in-memory sine addition) | 4.2.6 training only |

## Sub-tasks

### 4.1 Calibration Draws (`task4_1_draws.ipynb`)
- Calls `utils.build_draws` to generate `task4_results/draws.json` (v3, `query_definition = "fixed"`).
- For each of the 14 test ON sessions, samples non-nested calibration draws of size $k \in \{2, 5, 10\}$ (10 draws each) and $k = 20$ (1 full-pool draw) from the 20-trial pool (blocks 1–2), totaling 434 partitions.
- Evaluates all draws against a fixed 30-trial query (blocks 3–5); normalizes features using calibration trials only. Controls evaluate all 50 OFF trials.

### 4.2 EEGNet Decoder (`task4_2_eegnet.ipynb`)
- **CausalEEGNet:** Rebuilds braindecode `EEGNet` with explicit left-only padding for causality, `channel_count=35`, `samples=2000`, `outputs=2`, and `final_conv_length=1`. `pool_first × pool_second` must equal 50 to map 2000 samples to 40 bins.
- **Training:** Trains on OFF trials for 5 seeds using Muon (weight matrices, `LR=0.02`) and Adam (vectors, `LR=1e-3`) with NaN-masked MSE (`U.masked_mse`) and early stopping on validation $R^2$ (`MAX_EPOCHS=200`, `PATIENCE=20`, `MIN_DELTA=1e-4`).
- **4.2.10 Amp10 Evaluation:** Evaluates saved 4.2.5/4.2.6 checkpoints without retraining across `recorded`, `amp10`, `parrm_recorded`, and `parrm_amp10_reuse` arms. Re-estimating PARRM removes the amplified artifact; reusing the 1x template leaves 8x residual artifact.

### 4.3 PARRM + Ridge Refit (`task4_3_parrm_ridge.ipynb`)
- Uses `task3/task3_common.py` (`C.ridge_path`, `C.LAMBDAS`, `C.CLIP_Z = ±10`).
- Selects a single ridge penalty on ON validation sessions and refits on the $k$ calibration trials of each draw for raw and PARRM-cleaned features.

### 4.4 LoRA (`task4_4_eegnet_lora.py`)
- Adapts the five 4.2 EEGNet checkpoints with Hugging Face PEFT LoRA on the $k$ calibration trials of every draw in `draws.json`, and scores the same fixed 30-trial query as 4.2 and 4.3. Seed $s$ adapts checkpoint $s$; the five adapted models are also averaged into an ensemble.
- **Adapter:** the three ungrouped convolutions (temporal, separable pointwise, classifier), `lora_alpha = 2 × rank`, $B$ initialized to zero so $k = 0$ is the unadapted EEGNet. All base weights are frozen and BatchNorm stays in evaluation mode. Adam, `LR=1e-3`, full batch, masked MSE.
- **Selection:** rank $\in \{2, 4, 8\}$ and epochs $\in \{25, 50, 100, 200\}$ are chosen on the 28 training-day ON sessions only (`select`). The choice is rank 8 with 50 epochs (4,464 trainable parameters), saved in `task4_4_lora_choice.json`.
- **Arms:** `--arm recorded` (default) and `--arm amp10`, where calibration and query trials both come from the 10x recording.
- Subcommands: `bundle`, `check`, `select`, `test`, `finalize`. Only the $k = 20$ adapters are saved, in `checkpoints/lora/`.

### 4.5 DoRA (`task4_5_eegnet_dora.py`)
- The same runs with PEFT `LoraConfig(use_dora=True)`, which also trains one magnitude per output filter (26 more parameters). No new selection is made.
- `--setting matched` (default) keeps the LoRA configuration: rank 8, 50 epochs, `LR=1e-3`. `--setting paper` follows the DoRA authors' advice: half the rank (4) and a lower learning rate (`5e-4`).
- Subcommands: `bundle`, `check`, `test`, `finalize`. The $k = 20$ adapters are in `checkpoints/dora/`.

`compute_eegnet_lora_metrics.py` adds Pearson r and RMSE to the LoRA results. `--check-k20` compares the saved $k = 20$ adapters of the first session with the saved scores, and `--archived-only` recovers the metrics that need no new adaptation.

## Key Outputs (`task4_results/`)

Committed:

- **Draws:** `draws.json`
- **EEGNet:** `eegnet_sweep.csv`, `task4_2_seeds.csv`, `task4_2_eegnet_off.csv`, `task4_2_baseline_off.csv`, `task4_2_vs_ridge.csv`
- **GRU & Ridge:** `gru_sweep.csv`, `task4_3_parrm_ridge.csv`, `task4_3_summary.csv`
- **LoRA:** `task4_4_lora_selection.csv`, `task4_4_lora_selection_summary.csv`, `task4_4_lora_choice.json`, `task4_4_eegnet_lora.csv`, `task4_4_summary.csv`, and `task4_4_eegnet_lora_amp10.csv`, `task4_4_amp10_summary.csv` for the 10x arm
- **DoRA:** `task4_5_eegnet_dora.csv`, `task4_5_summary.csv`, `task4_5_dora_config.json`, and the same names with `_paper` and `_amp10`
- **MLP:** the `MLP/` folder (own README)

Outputs of earlier runs that are not committed: `task4_1_draws_summary.csv`, `task4_2_eegnet_amp10.csv`, `task4_2_amp10_summary.csv`, `amp10_noise_variance.csv`, `amp10_noise_summary.csv`, `task4_gru_final.csv`, `task4_gru_final_seeds.csv`, `decoder_comparison.csv`, `decoder_paired.csv`, `checkpoint_audit.csv`, `artifact_severity.csv`.