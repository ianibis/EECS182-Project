# Figures

```bash
.venv/bin/python figures/make_all.py
```

Runs every `plot_*.py` from the repo root and writes to `figures/output/`. Reruns are byte-identical (PDFs carry no timestamp). Full = needs the full dataset (`TASK3_DATA_ROOT`, or all 70 sessions in `data/export_outputs/`); others run on a clone.

| Script | Output | Inputs | Full |
|---|---|---|---|
| `plot_model_diagram.py` | `model_pipeline.png`, `input_visualisation.png` | committed session `250522-095740` | |
| `plot_causal_convolution_diagram.py` | `causal_convolution.png` | committed session `250520-095355` | |
| `plot_synthetic_frequency_diagram.py` | `synthetic_frequency_augmentation.{png,pdf}` | committed sessions | |
| `plot_model_architectures.py` | `fig1_linear_regression.png` | `task4/checkpoints/ridge_raw.npz` | |
| `plot_validation_animation.py` | `fig1_linear_regression_validation.{png,gif}` | `task4/checkpoints/ridge_raw.npz` | |
| `plot_eegnet_block_diagram.py` | `eegnet_block_diagram.{svg,pdf}` | none; PDF needs `rsvg-convert` | |
| `plot_eegnet_sampling_diagram.py` | `task4_2_sampling.svg` | none | |
| `plot_gru_block_diagram.py` | `gru_block_diagram.{svg,pdf,png}` | none; PDF/PNG need `rsvg-convert` | |
| `plot_seed_curves.py` | `fig_val_curves.png`, `eegnet_fig_seed_spread.png`, `fig_synthetic_frequency_curves.png` | `task4/training_logs/` | |
| `plot_per_model_curves.py` | `fig_curves_{eegnet,eegnet_fa,gru,mlp}.png` | `task4/training_logs/` | |
| `plot_training_loss.py` | `fig_training_loss.png` | `task4/training_logs/` | |
| `plot_validation_r2.py` | `fig_validation_r2.png` | `task4/training_logs/` | |
| `plot_gru_sweep.py` | `fig_gru_sweep.png` | `task4_results/gru_sweep.csv` | |
| `plot_data_pipeline_diagram.py` | `data_pipeline.svg`, `data_pipeline_table.tex` | `splits.json`, manifest, trial tables | ✓ |
| `plot_diagnostics.py` | `diagnostics/01–08_*.png` | ridge/MLP/GRU/EEGNet checkpoints, `task4_results/baselines/` | ✓ |
| `plot_eegnet_results.py` | `fig_perday_r2.png`, `fig_ensemble.png`, `fig_r2_vs_rmse.png`, `fig_artifact_{3,20}hz.png` | `task4_results/task4_2_eegnet_off.csv`, EEGNet checkpoints | ✓ |
| `plot_eval_metrics_by_day.py` | `fig_eval_{r2,r,loss}_by_day.png`, `eval_metrics_*.csv` | ridge, k-NN, MLP, GRU, EEGNet checkpoints | ✓ |
| `plot_parameter_sweeps.py` | `fig_parameter_sweeps.png`, `fig_ridge_mu_sweep.png`, `fig_knn_neighbor_sweep.png` | validation features | ✓ |
| `plot_figure1.py` … `plot_figure5.py` | `figure1`–`figure5` (paper) | `figures/source_data/*.csv`, `figures/assets/*.png` (not in the repo) | |

For the separate GRU and MLP sample plots, run `python run_gru_mlp_sample.py` from the checkout root. The [sample guide](../task3/GRU_MLP_SAMPLE.md) describes the inputs and output directory.

## Paper figures 1–5

They plot saved tables, not models. The inputs aren't committed; ask Zhen for them and copy them in:

| Figure | Files |
|---|---|
| 1 | `assets/brain_setup_cropped.png`, `assets/figure1_on_traces_crop.png` |
| 2 | `source_data/lfp_traces.csv`, `saved_spectra.csv`, `signal_examples.csv`, `ridge_pairs.csv` |
| 3 | `source_data/matched_per_draw.csv` |
| 4 | `source_data/trace_source_data.csv`, `control_per_session.csv` |
| 5 | `source_data/figure5_curve_per_seed.csv` |

Check lab data-sharing approval before committing LFP or velocity traces. `--source-dir` and `--output-dir` override the paths.

## Report figures

Every figure file in the final report, and where the repo gets it.

| Report file | Repo file | Match |
|---|---|---|
| `task4/fig_training_loss.png`, `fig_curves_{gru,eegnet,mlp}.png`, `fig_val_curves.png`, `fig_knn_neighbor_sweep.png` | `output/` (same names) | byte-identical |
| `task4/eegnet_block_diagram.pdf` | `output/eegnet_block_diagram.pdf` | renders pixel-identical |
| `task4/gru_block_diagram.png` | `output/gru_block_diagram.png` | same SVG, different rasterizer |
| `task5/fig_simulation_check.png`, `fig_diversity_test.png` | `task5_results/` (same names) | byte-identical |
| `figure1.pdf`, `figure2.pdf`, `figure4.pdf`, `figure5.pdf`, `task4/figure3_20hz.pdf` | `report/` | copied; `plot_figure*.py` need the inputs above |
| `training_curves_combined.pdf`, `validation_curves_collated.pdf` | `report/` | copied; no script in the repo |

`report/*.png` are 150 dpi previews of the copied PDFs for the README.
