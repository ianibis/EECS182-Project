# Task 4 results

Committed CSV artifacts for task 4. The notebooks and scripts write here through
`utils.TASK4_RESULTS`, so regenerating a notebook overwrites its rows in place.

| Path | Written by |
|---|---|
| `draws.json` | `task4/task4_1_draws.ipynb` — calibration partitions (v3, fixed query set) |
| `eegnet_sweep.csv` | 4.2 hyperparameter sweep |
| `task4_2_seeds.csv` | 4.2.5 five-seed baseline, validation R² per seed |
| `task4_2_baseline_off.csv`, `task4_2_eegnet_off.csv` | 4.2.5/4.2.6 per-session scores |
| `task4_2_vs_ridge.csv` | 4.2 comparison against the task 3.1 ridge baseline (19 lags) |
| `gru_sweep.csv` | GRU sweep (`kaggle/train_gru.py`) |
| `task4_3_parrm_ridge.csv`, `task4_3_summary.csv` | `task4/task4_3_parrm_ridge.ipynb` |
| `task4_4_lora_selection.csv`, `task4_4_lora_selection_summary.csv`, `task4_4_lora_choice.json` | `task4/task4_4_eegnet_lora.py select` — LoRA rank and epochs, chosen on training-day ON sessions |
| `task4_4_eegnet_lora.csv`, `task4_4_summary.csv` | `task4/task4_4_eegnet_lora.py test` — one row per session, k, draw and seed; mean R² per k |
| `task4_4_eegnet_lora_amp10.csv`, `task4_4_amp10_summary.csv` | the same with `--arm amp10` (10x recording) |
| `task4_5_eegnet_dora.csv`, `task4_5_summary.csv`, `task4_5_dora_config.json` | `task4/task4_5_eegnet_dora.py test` — DoRA with the LoRA configuration; `_paper` marks `--setting paper`, `_amp10` marks `--arm amp10` |
| `MLP/` | Task 4 MLP runs, one folder per evaluation protocol (see `MLP/README.md`) |

`task4/checkpoints/` holds the five-seed EEGNet checkpoints and the k = 20 LoRA and DoRA
adapters. The parquet score tables of the earlier baselines live in the local `results/`
folder and are not committed.
