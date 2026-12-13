import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task4 import utils

CHECKPOINTS = ROOT / 'task4' / 'checkpoints'
BY_DAY_CSV = ROOT / 'figures' / 'output' / 'eval_metrics_by_day.csv'
PER_SESSION_CSV = ROOT / 'figures' / 'output' / 'eval_metrics_per_session.csv'
FIGURES = ROOT / 'figures' / 'output'
SEEDS = [0, 1, 2, 3, 4]
MODEL_ORDER = [
    'Reference: session-mean predictor',
    'Ridge (raw, no adapt)',
    'Ridge (raw, refit k=20)',
    'k-NN (OFF bank)',
    'k-NN (in-context k=20)',
    'MLP (random seed 0)',
    'EEGNet (5-random-seed ensemble)',
    'EEGNet + frequency augmentation (5-random-seed ensemble)',
    'GRU 256 (5-random-seed ensemble)',
]
MODEL_STYLE = {
    'Reference: session-mean predictor': ('black', ':', 'D'),
    'Ridge (raw, no adapt)': ('#6baed6', '--', 'o'),
    'Ridge (raw, refit k=20)': ('#1f4e79', '-', 'o'),
    'k-NN (OFF bank)': ('#74c476', '--', 's'),
    'k-NN (in-context k=20)': ('#238b45', '-', 's'),
    'MLP (random seed 0)': ('#d62728', '-', '^'),
    'EEGNet (5-random-seed ensemble)': ('#8c564b', '-', 'v'),
    'EEGNet + frequency augmentation (5-random-seed ensemble)': ('#d9772a', '-', 'P'),
    'GRU 256 (5-random-seed ensemble)': ('#9467bd', '-', 'X'),
}

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})


def score(measured, predicted):
    return dict(
        mse=float(np.mean((measured - predicted) ** 2)),
        r2=float(np.mean(utils.r2_per_target(measured, predicted))),
        pearson_r=pearson_r(measured, predicted),
    )


def pearson_r(measured, predicted):
    values = []
    for column in range(measured.shape[1]):
        measured_centered = measured[:, column] - np.mean(measured[:, column])
        predicted_centered = predicted[:, column] - np.mean(predicted[:, column])
        denominator = np.sqrt(np.sum(measured_centered ** 2) * np.sum(predicted_centered ** 2))
        if denominator > 1e-12:
            values.append(float(np.sum(measured_centered * predicted_centered) / denominator))
    return float(np.mean(values)) if values else float('nan')


def plot_metric(metric, ylabel, title, out, zero_line=False):
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor='white')
    for label in MODEL_ORDER:
        values = [by_day[(by_day.day == day) & (by_day.model == label)][metric].iloc[0]
                  for day in days]
        color, linestyle, marker = MODEL_STYLE[label]
        ax.plot(days, values, linestyle, marker=marker, color=color, lw=1.5,
                ms=5, label=label)
    if zero_line:
        ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('test day (YYMMDD)')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, weight='bold')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, ncol=2, frameon=False, loc='upper center',
              bbox_to_anchor=(0.5, -0.22))
    fig.text(0.5, 0.005,
             'Fixed 30-trial stimulated query set; higher is better for R2 and r. '
             'Ridge and k-NN are closed-form / non-parametric and have no training loss.',
             ha='center', fontsize=7, color='#5c6670')
    fig.tight_layout(rect=[0, 0.10, 1, 0.96])
    fig.savefig(out, dpi=180, facecolor='white')
    plt.close(fig)
    print('wrote', out)


sessions = sorted(utils.sessions_in_split('test', utils.STIMULATION_ON))
calibration = utils.SPLITS['calibration']

train_features, train_velocity = utils.stack_session_bin_rows(
    utils.STIMULATION_OFF_TRAINING_SESSIONS, 'train', 'export_none', utils.LAG_COUNT)
ridge_fixed = utils.RidgeRegressor(1e5).fit(train_features, train_velocity)
knn_fixed = utils.KNNRegressor(200).fit(train_features, train_velocity)

mlp = utils.MLPRegressor(train_features.shape[1])
mlp.load_state_dict(torch.load(CHECKPOINTS / 'mlp_seed0.pt', map_location='cpu', weights_only=True))
mlp.eval()

gru_models = []
for seed in SEEDS:
    model = utils.GRURegressor(280, hidden=256, layers=1, dropout=0.0)
    model.load_state_dict(torch.load(CHECKPOINTS / f'gru_h256_seed{seed}.pt',
                                     map_location='cpu', weights_only=True))
    model.eval()
    gru_models.append(model)

eegnet_models = [utils.load_eegnet_checkpoint(f'task4_2_eegnet_seed{seed}') for seed in SEEDS]
eegnet_frequency_models = [
    utils.load_eegnet_checkpoint(f'task4_2_eegnet_synthetic_frequencies_seed{seed}')
    for seed in SEEDS]

rows = []
for session in sessions:
    day = session.split('-')[1]
    query = utils.load_split_dataset(session, 'query', 'export_none', utils.LAG_COUNT)
    query_features, query_velocity = utils.valid_bin_rows(query)
    subset = calibration[session]['subsets']['20'][0]
    calibration_features, calibration_velocity = utils.load_calibration_bin_rows(
        session, subset, calibration[session]['pool'], 'export_none', utils.LAG_COUNT)

    ridge_refit = utils.RidgeRegressor(1e5).fit(calibration_features, calibration_velocity)
    knn_refit = utils.KNNRegressor(min(200, len(calibration_features))).fit(
        calibration_features, calibration_velocity)

    tabular_predictions = {
        'Ridge (raw, no adapt)': ridge_fixed.predict(query_features),
        'Ridge (raw, refit k=20)': ridge_refit.predict(query_features),
        'k-NN (OFF bank)': knn_fixed.predict(query_features),
        'k-NN (in-context k=20)': knn_refit.predict(query_features),
        'MLP (random seed 0)': utils.predict(mlp, query_features),
        'Reference: session-mean predictor': np.tile(calibration_velocity.mean(axis=0),
                                                     (len(query_features), 1)),
    }
    for label, prediction in tabular_predictions.items():
        rows.append(dict(session=session, day=day, model=label,
                         n_bins=len(query_velocity), **score(query_velocity, prediction)))

    sequence_query = utils.load_split_dataset(session, 'query', 'export_none', 0)
    gru_prediction = np.mean([utils.predict_trial_bins(model, sequence_query)
                              for model in gru_models], axis=0)
    valid = sequence_query['valid_bins']
    rows.append(dict(session=session, day=day,
                     model='GRU 256 (5-random-seed ensemble)',
                     n_bins=int(valid.sum()),
                     **score(sequence_query['targets'][valid], gru_prediction[valid])))

    lfp_query = utils.load_lfp_split(session, 'query')
    eegnet_prediction = np.mean([utils.predict_trial_bins(model, lfp_query)
                                 for model in eegnet_models], axis=0)
    eegnet_frequency_prediction = np.mean([utils.predict_trial_bins(model, lfp_query)
                                           for model in eegnet_frequency_models], axis=0)
    valid = lfp_query['valid_bins']
    for label, prediction in [
            ('EEGNet (5-random-seed ensemble)', eegnet_prediction),
            ('EEGNet + frequency augmentation (5-random-seed ensemble)', eegnet_frequency_prediction)]:
        rows.append(dict(session=session, day=day, model=label,
                         n_bins=int(valid.sum()),
                         **score(lfp_query['targets'][valid], prediction[valid])))

    print(session, 'done', flush=True)

per_session = pd.DataFrame(rows)
per_session.to_csv(PER_SESSION_CSV, index=False)
by_day = per_session.groupby(['day', 'model'], as_index=False)[['mse', 'r2', 'pearson_r']].mean()
by_day.to_csv(BY_DAY_CSV, index=False)
print(by_day.to_string(index=False))
days = sorted(per_session.day.unique())

plot_metric('mse', 'evaluation loss (masked MSE, (cm/s)$^2$)',
            'Held-out evaluation loss by test day (all baselines)', FIGURES / 'fig_eval_loss_by_day.png')
plot_metric('r2', 'held-out R$^2$',
            'Held-out R$^2$ by test day (all baselines)', FIGURES / 'fig_eval_r2_by_day.png',
            zero_line=True)
plot_metric('pearson_r', 'held-out Pearson r',
            'Held-out Pearson r by test day (all baselines)', FIGURES / 'fig_eval_r_by_day.png',
            zero_line=True)
