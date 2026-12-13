# Task 4

Results go to `task4_results/`.

| File | Does |
|---|---|
| `utils.py` | loaders, metrics, training loop, draws, statistics |
| `task4_1_draws.ipynb` | 4.1 calibration draws |
| `task4_2_eegnet.ipynb` | 4.2 EEGNet; MLP, GRU, EEGNet classes |
| `task4_3_parrm_ridge.ipynb` | 4.3 PARRM + ridge refit; ridge, k-NN classes |
| `task4_4_eegnet_lora.py` | 4.4 LoRA recalibration |
| `task4_5_eegnet_dora.py` | 4.5 DoRA recalibration |
| `compute_eegnet_lora_metrics.py` | Pearson r and RMSE of the LoRA runs |
| `task4_repo_data.py` | check of the saved models on the repo's data |
| `checkpoints/` | EEGNet (5 seeds, plain and synthetic frequencies), LoRA/DoRA adapters (k = 20), ridge/MLP/GRU used by figures |
| `training_logs/` | EEGNet, GRU, MLP, LoRA, DoRA training curves |
| `MLP/` | MLP decoder ([README](MLP/README.md)) |

Model classes live in notebook cells tagged `MODELS:`. `utils.py` executes those cells, so scripts import them from `utils`.

## Check the saved models

```bash
.venv/bin/python task4/task4_repo_data.py --check
```

Scores the saved models on `Butters-250520-101021` (3 Hz) and `Butters-250530-103648` (20 Hz), compares every R² with the saved value, and prints `PASS` or `FAIL`. CPU: 90 s; all 106 scores match within 2 × 10⁻⁶. Output: `data/task4_partial/` (gitignored).

| Model | Checked per session |
|---|---|
| EEGNet (4.2) | 5 seeds + ensemble, recorded and 10× |
| EEGNet + synthetic frequencies (4.2.6) | 5 seeds, recorded |
| LoRA (4.4), k = 20 | 5 adapters + ensemble, recorded and 10× |
| DoRA (4.5), k = 20 | same, matched and paper settings |

Can't check: the 14-session averages, retraining (EEGNet trained on 14 sessions without stimulation; LoRA selected on 28 training sessions with stimulation), or k = 2, 5, 10 (only k = 20 adapters were saved). `compute_eegnet_lora_metrics.py` re-runs the adaptation, but results depend on the environment: on CPU (PyTorch 2.15, PEFT 0.22) the first k = 2 score differs from the saved Colab L4 run by 0.019 R².

`utils.py` looks for recordings in `TASK3_DATA_ROOT`, then `data/exports/`, then `data/export_outputs/` (the 6 committed sessions). With the full dataset the check covers all 14 test sessions.

## Full dataset

```bash
.venv/bin/pip install jupyterlab
export TASK3_DATA_ROOT=/path/to/full/dataset
.venv/bin/jupyter lab task4/
```

Run from the repo root.

- 10× semi-synthetic HDF5: `.venv/bin/python semisynthetic/EECS182_make_semisynthetic_h5.py --root data --split val-test --h5-only`
- GRU sweep and 5-seed ensemble (needs `data/features/export_none/`): `python kaggle/train_gru.py`
- LoRA and DoRA ran on a Colab GPU. Commands are in each script's header; `check` tests the setup first.

## Inputs

| Input | Shape | Used by |
|---|---|---|
| Features (35 channels × 8 features × 10 lags) | `(n_bins, 2800)` or `(n_trials, 40, 2800)` | ridge, k-NN, MLP, GRU |
| LFP, 1 kHz | `(n_trials, 35, 2000)` | EEGNet |
| Targets `(Index_vx, Index_vy)` | `(n_bins, 2)` or `(n_trials, 40, 2)` | all |

Each session with stimulation pairs with a same-day session without stimulation via `splits.json` (`off_reference`), scored as `r2_off_*`.

| Source | Path | Used by |
|---|---|---|
| Recorded | `data/export_outputs/h5_export_outputs/` | 4.2, 4.3, GRU |
| PARRM-cleaned | `data/features/parrm_none/` | 4.3, 4.2.10 |
| 10× semi-synthetic (`lfp + 9 × parrm_artifact`) | `data/semisynthetic/parrm_amp10/h5_export_outputs/` (2 committed) or `data/semi_synthetic/` (generated) | 4.2.10, LoRA/DoRA 10× arm |
| Synthetic frequencies | `utils.add_synthetic_frequencies` (in memory) | 4.2.6 training |

## Sub-tasks

**4.1 draws.** `utils.build_draws` writes `task4_results/draws.json`. For each of the 14 test sessions with stimulation: 10 draws each of k = 2, 5, 10 and one k = 20 draw from the 20-trial pool (blocks 1–2), 434 partitions in all. Every draw is scored on the fixed 30-trial query (blocks 3–5). Features are normalized with the calibration trials only. Controls use all 50 trials of the session without stimulation.

**4.2 EEGNet.** `CausalEEGNet` is braindecode `EEGNet` with left-only padding: 35 channels, 2000 samples, 2 outputs, `final_conv_length=1`; `pool_first × pool_second = 50` maps 2000 samples to 40 bins. 5 seeds, trained without stimulation, Muon (matrices, lr 0.02) + Adam (vectors, lr 1e-3), NaN-masked MSE, early stopping on validation R² (200 epochs max, patience 20, delta 1e-4). 4.2.10 scores the saved checkpoints on the `recorded`, `amp10`, `parrm_recorded` and `parrm_amp10_reuse` arms. Re-estimating PARRM removes the amplified artifact; reusing the 1× template leaves an 8× residual.

**4.3 PARRM + ridge.** Uses `task3/task3_common.py` (`ridge_path`, `LAMBDAS`, `CLIP_Z = ±10`). One ridge penalty is chosen on the validation sessions with stimulation, then refit on each draw's k trials, for raw and PARRM-cleaned features.

**4.4 LoRA.** PEFT LoRA on the three ungrouped convolutions (temporal, separable pointwise, classifier) of each 4.2 checkpoint, `lora_alpha = 2 × rank`, B starts at zero so k = 0 is the plain EEGNet. Base weights frozen, BatchNorm in eval mode, Adam lr 1e-3, full batch, masked MSE. Seed s adapts checkpoint s; the 5 are also ensembled. Rank ∈ {2, 4, 8} and epochs ∈ {25, 50, 100, 200} were chosen on the 28 training-day sessions with stimulation: rank 8, 50 epochs, 4,464 parameters (`task4_4_lora_choice.json`). Arms: `--arm recorded` (default), `--arm amp10`. Subcommands: `bundle`, `check`, `select`, `test`, `finalize`. Adapters: `checkpoints/lora/`.

**4.5 DoRA.** Same runs with `LoraConfig(use_dora=True)` (+26 magnitude parameters), no new selection. `--setting matched` (default): rank 8, 50 epochs, lr 1e-3. `--setting paper`: rank 4, lr 5e-4. Subcommands: `bundle`, `check`, `test`, `finalize`. Adapters: `checkpoints/dora/`.

`compute_eegnet_lora_metrics.py --check-k20` compares the saved k = 20 adapters of the first session with the saved scores; `--archived-only` recovers metrics that need no new adaptation.
