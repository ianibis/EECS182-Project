# GRU and MLP sample plots

The plotting scripts take the output directories created by the sample
commands on the [GRU branch][gru] and [MLP branch][mlp]. Install NumPy,
pandas and Matplotlib 3.7 or later. The plots read only CSV and JSON.

[gru]: https://github.com/ianibis/EECS182-Project/tree/gru-sample-reproducibility/task3
[mlp]: https://github.com/ianibis/EECS182-Project/tree/mlp-sample-reproducibility/task4/MLP

Run these commands from the root of the plot checkout. Set GRU_TRAIN and
MLP_TRAIN to the separate outputs from the respective training commands.
Set GRU_TEST and MLP_TEST to the outputs from the sample evaluators.
Each plot command requires a fresh output directory.

    plots=$(mktemp -d)
    python -B figures/plot_training_curves_sample.py --gru-output "$GRU_TRAIN" --mlp-output "$MLP_TRAIN" --output-dir "$plots/training"
    python -B figures/plot_validation_curves_sample.py --gru-output "$GRU_TRAIN" --mlp-output "$MLP_TRAIN" --output-dir "$plots/validation"
    python -B figures/plot_figure3_sample.py --split test --gru-output "$GRU_TEST" --mlp-output "$MLP_TEST" --output-dir "$plots/test"

For the validation comparison, use --split val and point each argument at
the corresponding validation output. The Figure 3 sample copy supports the
all-model and OFF-only MLP evaluators. To use the MLP ablation output, pass
its sessions.csv directly as --mlp-output. The copy uses the full calibration
rows with time correction and checks session keys and scored-bin counts
against GRU for each plotted MLP run.

All copies write PDF, SVG, PNG and the values shown. The training and
validation copies mark each model's selected epoch. The Figure 3 sample
copy displays R² and gain over the adapted time baseline for each available
session and input. These scores use 20 same-day OFF calibration trials.
The paper's Figure 3 uses separate matched-context draws with varying
calibration sizes and its original source tables.
