# Task 3: decoding during stimulation

Ridge, XGBoost and the stimulation monitor write to `task3_results/`; the GRU writes to `task3_results/gru/`.

| Script | Does |
| --- | --- |
| `task3_1_ridge.py` | 3.1 ridge, trained without stimulation, scored with stimulation |
| `task3_1_ridge_semisynthetic.py` | ridge on recorded, PARRM-cleaned and 10× features |
| `task3_1_ridge_gru_matched.py` | ridge with the GRU's 9 features, 19 lags, 20-trial same-day calibration |
| `task3_make_amp10_features.py` | 10× feature caches |
| `task3_2_parrm.py` | 3.2: ridge on recorded vs PARRM-cleaned features (k = 0), then PARRM + refit on k = 2, 5, 10, 20 |
| `task3_3_stif.py` | 3.3 stimulation-monitor-only control |
| `task3_1_xgboost.py` | optional tree model |
| `task3_repo_data.py` | check of the saved ridge decoder on the repo's data |

The Ridge and GRU archived checks run on the checked-in data. The GRU sample also supports short OFF training. See [GRU and MLP on the repository sample](GRU_MLP_SAMPLE.md).

Ridge features: LMP + 7 band powers per channel, 19 lags (1 s, as in the GRU) by default; earlier results used `--lags 9`. Ridge picks its own hyperparameters and differs from the 19-lag residual ridge in the project notes.

**3.2 refit.** The ridge decoder W0 is refit on k PARRM-cleaned trials per session with stimulation, minimizing `||Y - XW - b||² + mu ||W - W0||²`. The k trials are the 10 draws per session in `splits.json` (`calibration[session].subsets[k]`, blocks 1–2). mu is chosen per k on validation-day sessions with stimulation; scoring uses the query trials (blocks 3–5). The summary gives mean R² per condition and k, a 95% session bootstrap interval, and the fraction of the stimulation loss recovered. Features are normalized with the 20 calibration-pool trials (no labels), even when k < 20.

**GRU.** 35 channels × 9 features, 48-unit projection, 64-unit GRU, velocity-residual output with auxiliary speed and direction heads. 19 warm-up bins + 40 scored 50 ms bins per trial. 37,316 parameters; the ensemble averages 5 seeds.

## Check the saved ridge decoder

```sh
python task3/task3_repo_data.py --check
```

Scores the saved decoder on `Butters-250520-101021` (3 Hz) and `Butters-250530-103648` (20 Hz) and repeats the 3.2 refit, compares every R² with the saved value, and prints `PASS` or `FAIL`. 15 s; all 88 scores match within 1 × 10⁻¹¹. Output: `data/task3_partial/` (gitignored). With the full dataset it checks all 14 test sessions.

| Scored per session | Saved in |
| --- | --- |
| decoder on the same-day session without stimulation and on recorded, PARRM-cleaned and 10× features | `task3_2_test_results_lmp_bands_lags19.csv`, `task3_1_semisynthetic_test_results_lmp_bands_lags19.csv` |
| refit on k = 2, 5, 10, 20, every draw | `task3_2_traditional_test_draws_lmp_bands_lags19.csv` |

The decoder weights are loaded from `task3_results/task3_1_ridge_decoder_lmp_bands_lags19.npz`; `--save-decoder` refits them on the full dataset and reproduces every score exactly. λ and mu are loaded too: they were chosen on validation sessions that aren't in the repo.

## Full dataset

```sh
export TASK3_DATA_ROOT=/path/to/full/dataset
python -B task3/task3_1_ridge.py
python -B task3/task3_2_parrm.py
python -B task3/task3_3_stif.py
```

GRU training and calibration:

```sh
python -B task3/task3_gru_multitask_v1.py --mode augmented --target velocity --device cpu
python -B task3/task3_gru_full_finetune_v1.py --device cpu
python -B task3/task3_gru_temporal_adapt_v1.py --device cpu
python -B task3/task3_gru_ensemble.py --device cpu
```

The multitask script trains seed 1. The next two fit the saved calibration grids on validation-day pools. The ensemble reuses the archived peers of seed 1, or trains missing peers from a local seed-1 checkpoint. Keep generated checkpoints out of git.

GRU evaluation:

```sh
python -B task3/task3_gru_evaluate.py --device cpu --split val
python -B task3/task3_gru_verify.py --split validation
python -B task3/task3_gru_evaluate.py --device cpu --split test
python -B task3/task3_gru_verify.py --split test
python -B task3/task3_gru_results.py --device cpu --split val --dataset all
```

Each adaptation uses 20 same-day trials without stimulation and a time correction fitted on them, then scores 30 disjoint query trials per session, on: no stimulation, recorded 1×, 10×, PARRM-cleaned. This differs from the Task 4.1 draws.

`task3_gru_core.py` holds model loading, features, calibration and scoring; `task3_paths.py` maps repo and Box paths. Outputs: `task3_results/gru/{training,calibration,ensemble}/`, plus `sessions.csv` and `aggregate.csv` per split. The verifier writes `benchmark.csv` (score tolerance 1e-4, exact bin counts). The archived 5-seed R² without stimulation is 0.204977 (validation) and 0.197518 (test). `--self-test` exists on the ensemble, results and multitask scripts.

### Full-dataset inputs (GRU and MLP)

Paths are relative to `TASK3_DATA_ROOT` (the Box project root).

| Path | Holds |
| --- | --- |
| `EECS182_data_manifest.csv`, `splits.json` | sessions, days, trial split, same-day reference |
| `export_outputs/trials/`, `kinematics_v3/bins50ms/` | trial events, velocity labels |
| `features/export_none/`, `features/parrm_none/` | features of recorded and PARRM-cleaned recordings |
| `features/hf200_400_off/`, `features/task3_parrm_amp_hf_s0001p000/` | 200–400 Hz features, without and with stimulation |
| `features/task3_parrm_amp_s0010p000/`, `features/task3_parrm_amp_hf_s0010p000/` | 10× features |
| `semisynthetic/parrm_amp10/` | 10× recordings and `metadata.csv` |
| `Task4/results/feature_cache/` | optional cleaned 200–400 Hz cache; built from `parrm_outputs/parrm_h5/` if missing |
| `Task4/results/mlp/recorded_high_band/` | recorded 200–400 Hz training cache, if absent from `features/` |
| `results/task3/checkpoints/` | GRU seed 1 and ensemble seeds 2–5 |
| `Task4/results/mlp/{off,on_1x,on_10x}/checkpoint.pt` | archived MLPs |

Task-3 notes and findings: [task3_notes.md](task3_notes.md).
