# Main paper figures

Place `figure_scripts/` at the root of EECS182-Project (alongside `splits.json`). Run from any working directory. The default output directory is the repository's `figures/` directory.

```bash
python -m pip install numpy pandas matplotlib pillow
for n in 1 2 3 4 5; do python figure_scripts/plot_figure${n}.py; done
```

Figure 1 checks the repository README, splits and final setting. Copy the original raster assets into `figure_scripts/assets/`:
- `brain_setup_cropped.png`
- `figure1_on_traces_crop.png`

Figures 2–5 use the original analysis-generated source tables, not substitute scores from other experiments. Copy these files from the original figure output directories into `figure_scripts/source_data/` (or specify `--source-dir` separately for each script):

| Figure | Files |
|---|---|
| 2 | `lfp_traces.csv`, `saved_spectra.csv`, `signal_examples.csv`, `ridge_pairs.csv` |
| 3 | `matched_per_draw.csv` |
| 4 | `trace_source_data.csv`, `control_per_session.csv` |
| 5 | `figure5_curve_per_seed.csv` |

These files are not included in this package and were not found in the repository directories inspected. They were written by the original uploaded scripts. Retain the original scripts and analysis outputs privately for upstream provenance. Check lab data-sharing approval before committing any source data, particularly LFP and velocity traces or session-level data.

The revised scripts retain the original rendering and day-bootstrap functions. They do not redo model inference, checkpoint checks, or query-mask verification; those checks belong to the upstream analysis that generated the source tables. No local Python helper modules or model checkpoints are required for rendering. Python syntax and CLI startup were checked; full rendering with the actual source tables and assets could not be tested because those files were not supplied.


## Poster and supplementary outputs

Run from the repository root:

```bash
git fetch origin eegnet-lora
python figures/plot_supplementary.py
python figures/plot_figure3.py --include-lora
```

The first command for plotting reads the committed result CSVs and histories, with
LoRA results read locally if present or from `origin/eegnet-lora` using git show.
Alternatively specify `--lora-root /path/to/eegnet-lora-worktree` or
`--lora-ref eegnet-lora`. It writes PNG/PDF/SVG files and source tables to
`figures/supplementary/` (override with `--output-dir`). No training is performed.
Use `--skip-lora` if those results are not available.

| Output | Content |
|---|---|
| transformer_training_mse | Three transformer variants, five seeds |
| transformer_validation_curves | Held-out masked MSE and validation R² |
| transformer_optimization_combined | All three metrics in one figure |
| transformer_validation_vs_k | Validation scores by calibration size |
| transformer_training_and_validation; curves_* | Alternate combined and individual views |
| baseline_training_validation_combined; baseline_train_curves; baseline_validation_curves; baseline_curves_* | Committed archived GRU/MLP and five-seed EEGNet histories |
| figure3_eegnet_lora | Recorded and 10× LoRA calibration, mean individual scores and prediction ensemble |
| eegnet_lora_adaptation_loss | Test calibration loss by epoch and k, averaged within session and across sessions |
| eegnet_lora_selection | Training-split rank/epoch selection |
| transformer_training_cost | Recorded elapsed minutes, including periodic evaluation |
| accuracy_vs_parameters; parameter_counts.csv | Analytic counts; selected saved model scores, source-specific masks |
| saved_r2_comparison | Archived/native R² curves when private common-mask sources are unavailable; descriptive only |

For additional local GRU/MLP training histories use `--extra-history manifest.json`.
The manifest is a JSON list of objects with keys `label`, `files` (relative CSV
paths with epoch and train_loss), `validation_column`, `validation_label`, and
optional `color`. Each object must contain only one configuration. Additional
runs are not assumed to have the same stopping rule as the archived runs.
The committed 64-unit GRU and MLP logs do not stand in for newer jitter runs.

The optional Figure 3 LoRA comparison preserves all original Figure 3 outputs
and adds `figure3_with_lora_r2` only. It requires the original matched_per_draw.csv.
LoRA result files contain R², not Pearson r or RMSE. Their query masks and draw
sets have not been verified against the common-mask source data; the added
comparison explicitly labels that difference and uses source-specific intervals.
No missing metrics are imputed. For a strict matched comparison, regenerate
predictions for the shared query IDs and masks first.

The historical scripts in scripts/ and task5/ remain unchanged. Run
`python task5/task5_check_simulation.py` for the original simulation check
when raw data are available; the committed `task5_results/fig_simulation_check.png`
can be used without regeneration. Figures 1–5 still require the private source
assets/tables documented above. This addition does not reconstruct missing
upstream inference/export code.

Training times in transformer histories are cumulative elapsed minutes; do
not interpret them as inference latency. The GRU benchmark CSV is a numerical
agreement check, not a time benchmark. Parameter counts describe model size,
not FLOPs or runtime; a five-seed unmerged ensemble requires five models.
LoRA's adapter count is analytic for the committed rank and target layers,
and can be verified using the training script's own verify command.

## Complete EEGNet-LoRA metrics and poster panels

In an EEGNet-LoRA checkout with the original Box data and saved checkpoints:
```bash
python task4/compute_eegnet_lora_metrics.py
```
The script lives on the eegnet-lora branch. It reproduces the unsaved k=2,5,10
adaptations, uses the k=20 saved adapters and k=0 base checkpoints, and checks
each recomputed component R² against the original result CSV. It writes
task4_4_metrics_{recorded,amp10}.csv and the corresponding _summary.csv files
under task4_results (or --output-dir). Native query and OFF-control masks are
not assumed to equal the common masks. The summary averages draws/seeds within
sessions, then uses a 10,000-replicate OFF-reference cluster bootstrap.

In the poster-figure-updates checkout, with the original private source tables:
```bash
python figures/plot_figure3.py --source-dir /path/to/source_data --include-lora --lora-metrics-dir /path/to/LoRA/task4_results
python figures/plot_figure4.py --source-dir /path/to/source_data
python figures/plot_figure5.py --source-dir /path/to/source_data
python figures/plot_supplementary.py --source-dir /path/to/source_data --lora-metrics-dir /path/to/LoRA/task4_results
```
All previous figure names remain available. New outputs:
- figure3_with_lora_metrics and figure3_eegnet_lora_metrics: three metric panels,
  separately for pooled, 3 Hz and 20 Hz, with standalone metric versions.
- figure4_controls_{r2,pearson_r,rmse_cm_s}: standalone Transformer controls.
- figure5_{r2,pearson_r,rmse_cm_s}: standalone Transformer ablation panels.
- accuracy_vs_parameters_metrics: mean individual scores at k=20 for the
  Transformer variants and EEGNet-LoRA, separately labeled native/common masks.

The original Figure 4 control and Figure 5 ablation comparisons remain
Transformer-specific; LoRA does not implement those controls. No fabricated
metric values, common-mask claims or computational timing estimates are added.
