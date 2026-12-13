"""Held-out evaluation metrics (MSE, R2, Pearson r) for every baseline, per day.

All metrics are computed on the fixed 30-trial stimulated query set. Sessions
are scored independently, then averaged within the five test days. Ridge and
k-NN are refit per session for the adapted rows; the fixed rows use the
stimulation-off training data only.
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'task4'))
os.chdir(ROOT)
import utils as U

OUT_BY_DAY = os.path.join('results', 'eval_metrics_by_day.csv')
OUT_PER_SESSION = os.path.join('results', 'eval_metrics_per_session.csv')
FIG_LOSS = os.path.join('reports', 'figures', 'fig_eval_loss_by_day.png')
FIG_R2 = os.path.join('reports', 'figures', 'fig_eval_r2_by_day.png')
FIG_R = os.path.join('reports', 'figures', 'fig_eval_r_by_day.png')
SEEDS = [0, 1, 2, 3, 4]

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})


def metrics(y, pred):
    return dict(
        mse=float(np.mean((y - pred) ** 2)),
        r2=float(np.mean(U.r2_per_target(y, pred))),
        pearson_r=pearson_r(y, pred),
    )


def pearson_r(y, pred):
    values = []
    for column in range(y.shape[1]):
        y_column = y[:, column] - np.mean(y[:, column])
        p_column = pred[:, column] - np.mean(pred[:, column])
        denominator = np.sqrt(np.sum(y_column ** 2) * np.sum(p_column ** 2))
        if denominator > 1e-12:
            values.append(float(np.sum(y_column * p_column) / denominator))
    return float(np.mean(values)) if values else float('nan')


sessions = sorted(U.sessions_in_split('test', U.STIMULATION_ON))
calibration = U.SPLITS['calibration']

# Fixed tabular models: ridge and k-NN use stimulation-off training windows only.
X_train, y_train = U.stack_session_bin_rows(
    U.STIMULATION_OFF_TRAINING_SESSIONS, 'train', 'export_none', U.LAG_COUNT)
ridge_fixed = U.RidgeRegressor(1e5).fit(X_train, y_train)
knn_fixed = U.KNNRegressor(200).fit(X_train, y_train)

mlp = U.MLPRegressor(X_train.shape[1])
mlp.load_state_dict(torch.load('results/checkpoints/mlp_seed0.pt',
                               map_location='cpu', weights_only=True))
mlp.eval()

gru_models = []
for seed in SEEDS:
    model = U.GRURegressor(280, hidden=256, layers=1, dropout=0.0)
    model.load_state_dict(torch.load(
        f'results/checkpoints/gru_h256_seed{seed}.pt', map_location='cpu',
        weights_only=True))
    model.eval()
    gru_models.append(model)

eegnet_models = [U.load_eegnet_checkpoint(f'task4_2_eegnet_seed{seed}')
                 for seed in SEEDS]
eegnet_freq_models = [
    U.load_eegnet_checkpoint(f'task4_2_eegnet_synthetic_frequencies_seed{seed}')
    for seed in SEEDS]

rows = []
for session in sessions:
    day = session.split('-')[1]
    query = U.load_split_dataset(session, 'query', 'export_none', U.LAG_COUNT)
    X_query, y_query = U.valid_bin_rows(query)
    subset = calibration[session]['subsets']['20'][0]
    X_cal, y_cal = U.load_calibration_bin_rows(
        session, subset, calibration[session]['pool'], 'export_none', U.LAG_COUNT)

    ridge_refit = U.RidgeRegressor(1e5).fit(X_cal, y_cal)
    knn_refit = U.KNNRegressor(min(200, len(X_cal))).fit(X_cal, y_cal)

    tabular = {
        'Ridge (raw, no adapt)': ridge_fixed.predict(X_query),
        'Ridge (raw, refit k=20)': ridge_refit.predict(X_query),
        'k-NN (OFF bank)': knn_fixed.predict(X_query),
        'k-NN (in-context k=20)': knn_refit.predict(X_query),
        'MLP (random seed 0)': U.predict(mlp, X_query),
        'Reference: session-mean predictor': np.tile(y_cal.mean(axis=0), (len(X_query), 1)),
    }
    for label, pred in tabular.items():
        rows.append(dict(session=session, day=day, model=label,
                         n_bins=len(y_query), **metrics(y_query, pred)))

    gru_query = U.load_split_dataset(session, 'query', 'export_none', 0)
    gru_pred = np.mean([U.predict_trial_bins(model, gru_query)
                        for model in gru_models], axis=0)
    valid = gru_query['valid_bins']
    rows.append(dict(session=session, day=day,
                     model='GRU 256 (5-random-seed ensemble)',
                     n_bins=int(valid.sum()),
                     **metrics(gru_query['targets'][valid], gru_pred[valid])))

    eeg_query = U.load_lfp_split(session, 'query')
    eeg_pred = np.mean([U.predict_trial_bins(model, eeg_query)
                        for model in eegnet_models], axis=0)
    eeg_freq_pred = np.mean([U.predict_trial_bins(model, eeg_query)
                             for model in eegnet_freq_models], axis=0)
    valid = eeg_query['valid_bins']
    for label, pred in [
            ('EEGNet (5-random-seed ensemble)', eeg_pred),
            ('EEGNet + frequency augmentation (5-random-seed ensemble)', eeg_freq_pred)]:
        rows.append(dict(session=session, day=day, model=label,
                         n_bins=int(valid.sum()),
                         **metrics(eeg_query['targets'][valid], pred[valid])))

    print(session, 'done', flush=True)

frame = pd.DataFrame(rows)
frame.to_csv(OUT_PER_SESSION, index=False)
by_day = (frame.groupby(['day', 'model'], as_index=False)[['mse', 'r2', 'pearson_r']]
          .mean())
by_day.to_csv(OUT_BY_DAY, index=False)
print(by_day.to_string(index=False))

order = [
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
style = {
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
days = sorted(frame.day.unique())


def plot_metric(metric, ylabel, title, out, zero_line=False):
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor='white')
    for label in order:
        values = [by_day[(by_day.day == day) & (by_day.model == label)][metric].iloc[0]
                  for day in days]
        color, linestyle, marker = style[label]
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


plot_metric('mse', 'evaluation loss (masked MSE, (cm/s)$^2$)',
            'Held-out evaluation loss by test day (all baselines)', FIG_LOSS)
plot_metric('r2', 'held-out R$^2$',
            'Held-out R$^2$ by test day (all baselines)', FIG_R2, zero_line=True)
plot_metric('pearson_r', 'held-out Pearson r',
            'Held-out Pearson r by test day (all baselines)', FIG_R,
            zero_line=True)
