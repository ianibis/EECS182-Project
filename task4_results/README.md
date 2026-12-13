# Task 4 results

Scripts write here through `utils.TASK4_RESULTS`; rerunning a notebook overwrites its rows.

| File | Written by |
|---|---|
| `draws.json` | `task4_1_draws.ipynb`: calibration partitions (v3, fixed query) |
| `eegnet_sweep.csv` | 4.2 hyperparameter sweep |
| `task4_2_seeds.csv` | 4.2.5 five seeds, validation R² |
| `task4_2_baseline_off.csv`, `task4_2_eegnet_off.csv` | 4.2.5/4.2.6 per-session scores |
| `task4_2_vs_ridge.csv` | 4.2 vs the 19-lag task 3.1 ridge |
| `gru_sweep.csv` | `kaggle/train_gru.py` |
| `task4_3_parrm_ridge.csv`, `task4_3_summary.csv` | `task4_3_parrm_ridge.ipynb` |
| `task4_4_lora_selection*.csv`, `task4_4_lora_choice.json` | `task4_4_eegnet_lora.py select` |
| `task4_4_eegnet_lora.csv`, `task4_4_summary.csv` | `task4_4_eegnet_lora.py test`: one row per session, k, draw, seed; mean R² per k |
| `*_amp10*` | same with `--arm amp10` |
| `task4_5_eegnet_dora.csv`, `task4_5_summary.csv`, `task4_5_dora_config.json` | `task4_5_eegnet_dora.py test`; `_paper` = `--setting paper` |
| `baselines/results_*.parquet` | earlier ridge, k-NN, MLP, GRU, EEGNet score tables, read by the figures |
| `MLP/` | MLP runs ([README](MLP/README.md)) |

Not committed (earlier runs): `task4_1_draws_summary.csv`, `task4_2_eegnet_amp10.csv`, `task4_2_amp10_summary.csv`, `amp10_noise_*.csv`, `task4_gru_final*.csv`, `decoder_*.csv`, `checkpoint_audit.csv`, `artifact_severity.csv`.
