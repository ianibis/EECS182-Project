# Recalibrating a brain decoder under epidural stimulation

We decode fingertip velocity (`Index_vx_cm`, `Index_vy_cm`, 50 ms bins, 40 bins per trial) from motor-cortex LFP while epidural amplitude-modulated stimulation is on, then recalibrate the decoder from k labeled trials. Decoders: ridge (with PARRM cleaning and refit), k-NN, MLP, GRU, EEGNet (with LoRA and DoRA), and in-context transformers.

## Data

One macaque (Butters), 35 of 64 channels, 70 sessions on 26 days, 50 rewarded trials per session.

| Condition | Sessions |
|---|---:|
| No stimulation | 22 |
| 3 Hz AM (3.5 kHz carrier, 1.75 mA) | 22 |
| 20 Hz AM (3.5 kHz carrier, 1.75 mA) | 26 |

- `EECS182_data_manifest.csv`: one row per session.
- `conditions_eACS_AM-kHz_v2.csv`: all 102 candidate sessions with inclusion decisions.
- `splits.json`: whole days to train (18), validation (3), test (5).

The repo holds 6 of the 70 sessions: train `250522-095740`, validation `250523-095602`, test `250520-095355`, `250530-102909` (no stimulation), `250520-101021` (3 Hz), `250530-103648` (20 Hz). Everything else needs the full dataset (about 15 GB, not shareable).

## Setup

```bash
git lfs install && git lfs pull
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Windows: use `.venv\Scripts\python`.

## Redraw the figures

```bash
.venv/bin/python figures/make_all.py
```

Figures go to `figures/output/` (committed; see [Figures](#figures)). Scripts that need the full dataset are skipped unless `TASK3_DATA_ROOT` is set. [figures/README.md](figures/README.md) lists every script and its inputs.

## Check the saved models

Each check scores saved models on the two committed test sessions with stimulation, compares every R² with the saved value, and prints `PASS` or `FAIL`.

```bash
.venv/bin/python task3/task3_repo_data.py --check   # ridge + refits, 15 s
.venv/bin/python task4/task4_repo_data.py --check   # EEGNet, LoRA, DoRA (k = 20), 90 s
.venv/bin/python task5/task5_repo_data.py --check   # transformers + labels-only, 3-4 min
```

Output goes to `data/task*_partial/` (gitignored). The six sessions support the checks for the scores shown on the available recordings. Full test averages, model selection and full training require the full dataset. The sample does not include saved LoRA or DoRA adapters at k < 20.

## GRU and MLP sample workflow

Run `python run_gru_mlp_sample.py` for sample checks, short OFF training and sample plots. The workflow reads the checked-in data and writes to a fresh output directory. See the [sample guide](task3/GRU_MLP_SAMPLE.md) for individual commands.

## Results

Test R², mean over the 14 test sessions with stimulation, 30 query trials each.

| Decoder | k | 3 Hz | 20 Hz | All | Source |
|---|---:|---:|---:|---:|---|
| Ridge, same-day session without stimulation | – | 0.046 | 0.041 | 0.044 | `task3_results/task3_2_traditional_summary_lmp_bands_lags19.csv` |
| Ridge | 0 | 0.031 | 0.029 | 0.030 | same |
| Ridge + PARRM | 0 | 0.030 | 0.031 | 0.031 | same |
| Ridge + PARRM + refit | 20 | 0.056 | 0.080 | 0.068 | same |
| EEGNet, 5-seed ensemble | 0 | −0.180 | 0.105 | −0.038 | `task4_results/task4_2_eegnet_off.csv` |
| EEGNet + synthetic frequencies, 5-seed mean | 0 | 0.025 | 0.040 | 0.033 | same |
| EEGNet + LoRA, 5-seed ensemble | 20 | 0.054 | 0.148 | 0.101 | `task4_results/task4_4_eegnet_lora.csv` |
| EEGNet + DoRA, 5-seed ensemble | 20 | 0.051 | 0.147 | 0.099 | `task4_results/task4_5_eegnet_dora.csv` |
| Labels-only baseline (no brain signal) | 20 | 0.150 | 0.141 | 0.146 | `task5_results/scores_test.csv` |
| Transformer, 5-seed mean | 20 | 0.173 | 0.210 | 0.191 | same |
| Transformer + ridge + jitter, 5-seed ensemble | 20 | 0.294 | 0.306 | 0.300 | `task5_results/improve_test_scores.csv` |

The monkey repeats a fixed reach sequence, so the labels-only baseline already reaches 0.146. GRU and MLP results: `task3_results/gru/`, `task4_results/MLP/`.

## Full dataset 

```bash
export TASK3_DATA_ROOT=/path/to/full/dataset
```

Then follow [task3](task3/task3_README.md), [task4](task4/README.md), [task5](task5/README.md). The 10× semi-synthetic recordings (`recorded + 9 × PARRM artifact`): [semisynthetic/README.md](semisynthetic/README.md). 

Please note that the full dataset is not publicly shareable due to privacy restrictions for sensitive data. We have provided six sessions as a sample to run the code. 

## Layout

```text
EECS182_NHP_data_loader.py   session, LFP, kinematics reader
EECS182_NHP_features.py      LMP and band-power features
task3/  task3_results/       ridge, XGBoost, PARRM, StiF, GRU
task4/  task4_results/       draws, EEGNet, LoRA, DoRA, PARRM ridge, MLP
task5/  task5_results/       in-context transformers
figures/                     figure scripts, make_all.py, output/
semisynthetic/               10× artifact recordings
kaggle/                      Kaggle training bundles
data/                        6 sessions, PARRM (LFS), task 5 runs
```

## Figures

### Paper figures

Copies of the report's PDFs; their source tables aren't in the repo, so `make_all.py` can't redraw them.

<table>
<tr><td align="center"><a href="figures/report/figure1.pdf"><img src="figures/report/figure1.png" width="260"></a><br>Fig. 1: paradigm and decoding framework</td><td align="center"><a href="figures/report/figure2.pdf"><img src="figures/report/figure2.png" width="260"></a><br>Fig. 2: stimulation artifacts and conventional decoding</td><td align="center"><a href="figures/report/figure3_20hz.pdf"><img src="figures/report/figure3_20hz.png" width="260"></a><br>Fig. 3: decoding vs calibration trials, 20 Hz</td></tr>
<tr><td align="center"><a href="figures/report/figure4.pdf"><img src="figures/report/figure4.png" width="260"></a><br>Fig. 4: neural dependence of transformer decoding</td><td align="center"><a href="figures/report/figure5.pdf"><img src="figures/report/figure5.png" width="260"></a><br>Fig. 5: ridge calibration and temporal jitter</td><td align="center"><a href="figures/report/training_curves_combined.pdf"><img src="figures/report/training_curves_combined.png" width="260"></a><br>Training curves, all models</td></tr>
<tr><td align="center"><a href="figures/report/validation_curves_collated.pdf"><img src="figures/report/validation_curves_collated.png" width="260"></a><br>Validation curves, all models</td><td></td><td></td></tr>
</table>

### Data and models

<table>
<tr><td align="center"><a href="figures/output/model_pipeline.png"><img src="figures/output/model_pipeline.png" width="260"></a><br>Input, model, output for one trial</td><td align="center"><a href="figures/output/input_visualisation.png"><img src="figures/output/input_visualisation.png" width="260"></a><br>Decoder inputs for one trial</td><td align="center"><a href="figures/output/data_pipeline.svg"><img src="figures/output/data_pipeline.svg" width="260"></a><br>Data pipeline and splits</td></tr>
<tr><td align="center"><a href="figures/output/causal_convolution.png"><img src="figures/output/causal_convolution.png" width="260"></a><br>Causal convolution padding</td><td align="center"><a href="figures/output/eegnet_block_diagram.svg"><img src="figures/output/eegnet_block_diagram.svg" width="260"></a><br>EEGNet</td><td align="center"><a href="figures/output/task4_2_sampling.svg"><img src="figures/output/task4_2_sampling.svg" width="260"></a><br>EEGNet trial sampling</td></tr>
<tr><td align="center"><a href="figures/output/gru_block_diagram.svg"><img src="figures/output/gru_block_diagram.svg" width="260"></a><br>GRU</td><td align="center"><a href="figures/output/synthetic_frequency_augmentation.png"><img src="figures/output/synthetic_frequency_augmentation.png" width="260"></a><br>Synthetic frequency augmentation</td><td align="center"><a href="figures/output/fig1_linear_regression.png"><img src="figures/output/fig1_linear_regression.png" width="260"></a><br>Ridge decoder</td></tr>
<tr><td align="center"><a href="figures/output/fig1_linear_regression_validation.gif"><img src="figures/output/fig1_linear_regression_validation.gif" width="260"></a><br>Ridge on a validation trial</td><td></td><td></td></tr>
</table>

### Training and sweeps

<table>
<tr><td align="center"><a href="figures/output/fig_val_curves.png"><img src="figures/output/fig_val_curves.png" width="260"></a><br>EEGNet validation R², 5 seeds</td><td align="center"><a href="figures/output/eegnet_fig_seed_spread.png"><img src="figures/output/eegnet_fig_seed_spread.png" width="260"></a><br>EEGNet seed spread</td><td align="center"><a href="figures/output/fig_synthetic_frequency_curves.png"><img src="figures/output/fig_synthetic_frequency_curves.png" width="260"></a><br>Synthetic-frequency runs</td></tr>
<tr><td align="center"><a href="figures/output/fig_training_loss.png"><img src="figures/output/fig_training_loss.png" width="260"></a><br>Training loss</td><td align="center"><a href="figures/output/fig_validation_r2.png"><img src="figures/output/fig_validation_r2.png" width="260"></a><br>Validation R²</td><td align="center"><a href="figures/output/fig_curves_eegnet.png"><img src="figures/output/fig_curves_eegnet.png" width="260"></a><br>EEGNet curves</td></tr>
<tr><td align="center"><a href="figures/output/fig_curves_eegnet_fa.png"><img src="figures/output/fig_curves_eegnet_fa.png" width="260"></a><br>EEGNet + synthetic frequencies curves</td><td align="center"><a href="figures/output/fig_curves_gru.png"><img src="figures/output/fig_curves_gru.png" width="260"></a><br>GRU curves</td><td align="center"><a href="figures/output/fig_curves_mlp.png"><img src="figures/output/fig_curves_mlp.png" width="260"></a><br>MLP curves</td></tr>
<tr><td align="center"><a href="figures/output/fig_gru_sweep.png"><img src="figures/output/fig_gru_sweep.png" width="260"></a><br>GRU width sweep</td><td align="center"><a href="figures/output/fig_ridge_mu_sweep.png"><img src="figures/output/fig_ridge_mu_sweep.png" width="260"></a><br>Ridge μ sweep</td><td align="center"><a href="figures/output/fig_knn_neighbor_sweep.png"><img src="figures/output/fig_knn_neighbor_sweep.png" width="260"></a><br>k-NN neighbor sweep</td></tr>
<tr><td align="center"><a href="figures/output/fig_parameter_sweeps.png"><img src="figures/output/fig_parameter_sweeps.png" width="260"></a><br>Ridge and k-NN sweeps</td><td></td><td></td></tr>
</table>

### Results

<table>
<tr><td align="center"><a href="figures/output/fig_perday_r2.png"><img src="figures/output/fig_perday_r2.png" width="260"></a><br>R² per day, with and without stimulation</td><td align="center"><a href="figures/output/fig_ensemble.png"><img src="figures/output/fig_ensemble.png" width="260"></a><br>Seeds vs ensemble</td><td align="center"><a href="figures/output/fig_r2_vs_rmse.png"><img src="figures/output/fig_r2_vs_rmse.png" width="260"></a><br>Predictions, scatter, RMSE per day</td></tr>
<tr><td align="center"><a href="figures/output/fig_eval_r2_by_day.png"><img src="figures/output/fig_eval_r2_by_day.png" width="260"></a><br>Held-out R² per day</td><td align="center"><a href="figures/output/fig_eval_r_by_day.png"><img src="figures/output/fig_eval_r_by_day.png" width="260"></a><br>Held-out Pearson r per day</td><td align="center"><a href="figures/output/fig_eval_loss_by_day.png"><img src="figures/output/fig_eval_loss_by_day.png" width="260"></a><br>Held-out MSE per day</td></tr>
<tr><td align="center"><a href="figures/output/fig_artifact_3hz.png"><img src="figures/output/fig_artifact_3hz.png" width="260"></a><br>3 Hz artifact: raw LFP and cycle fold</td><td align="center"><a href="figures/output/fig_artifact_20hz.png"><img src="figures/output/fig_artifact_20hz.png" width="260"></a><br>20 Hz artifact: raw LFP and cycle fold</td><td></td></tr>
</table>

### Diagnostics

<table>
<tr><td align="center"><a href="figures/output/diagnostics/01_method_comparison.png"><img src="figures/output/diagnostics/01_method_comparison.png" width="260"></a><br>Method comparison</td><td align="center"><a href="figures/output/diagnostics/02_training_curves.png"><img src="figures/output/diagnostics/02_training_curves.png" width="260"></a><br>Training curves</td><td align="center"><a href="figures/output/diagnostics/03_ridge_weights.png"><img src="figures/output/diagnostics/03_ridge_weights.png" width="260"></a><br>Ridge weights</td></tr>
<tr><td align="center"><a href="figures/output/diagnostics/04_knn_neighbors.png"><img src="figures/output/diagnostics/04_knn_neighbors.png" width="260"></a><br>k-NN neighbors</td><td align="center"><a href="figures/output/diagnostics/05_prediction_scatter.png"><img src="figures/output/diagnostics/05_prediction_scatter.png" width="260"></a><br>Prediction scatter</td><td align="center"><a href="figures/output/diagnostics/06_trial_speed.png"><img src="figures/output/diagnostics/06_trial_speed.png" width="260"></a><br>Trial speed</td></tr>
<tr><td align="center"><a href="figures/output/diagnostics/07_error_vs_speed.png"><img src="figures/output/diagnostics/07_error_vs_speed.png" width="260"></a><br>Error vs speed</td><td align="center"><a href="figures/output/diagnostics/08_eegnet_filters.png"><img src="figures/output/diagnostics/08_eegnet_filters.png" width="260"></a><br>EEGNet filters</td><td></td></tr>
</table>

