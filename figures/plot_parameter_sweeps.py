import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task4 import utils

COLORS = {'raw': '#2f5d8a', 'parrm': '#d9772a', 'bank': '#2f7d5c', 'cal': '#7b4fa3'}
LAGS = 9
VAL_SESSIONS_OFF = utils.sessions_in_split('val', 0)
VAL_SESSIONS_ON = utils.sessions_in_split('val', 1)


def score_r2_rmse(measured, predicted):
    error = measured - predicted
    return float(utils.mean_r2(measured, predicted)), float(np.sqrt(np.mean(error ** 2)))


def load_validation_sets(variant):
    return {
        'off': [utils.valid_bin_rows(utils.load_split_dataset(session, 'query', variant, LAGS))
                for session in VAL_SESSIONS_OFF],
        'on': [utils.valid_bin_rows(utils.load_split_dataset(session, 'query', variant, LAGS))
               for session in VAL_SESSIONS_ON],
    }


def score_per_session(model, validation_sets):
    scores = {'off': [], 'on': []}
    for group, sessions in validation_sets.items():
        for features, velocity in sessions:
            scores[group].append(score_r2_rmse(velocity, model.predict(features)))
    return {group: (float(np.mean([r2 for r2, _ in values])),
                    float(np.mean([rmse for _, rmse in values])))
            for group, values in scores.items()}


def plot_ridge_sweep(ax_r2, ax_rmse):
    curves = [
        ('raw',   'off', '-',  COLORS['raw'],   'Ridge, raw features - OFF validation'),
        ('raw',   'on',  '--', COLORS['raw'],   'Ridge, raw features - ON validation'),
        ('parrm', 'off', '-',  COLORS['parrm'], 'Ridge, PARRM features - OFF validation'),
        ('parrm', 'on',  '--', COLORS['parrm'], 'Ridge, PARRM features - ON validation'),
    ]
    for ax, metric_index, ylabel in [
            (ax_r2, 0, 'validation R2'),
            (ax_rmse, 1, 'validation RMSE (cm/s)')]:
        for variant, group, style, color, label in curves:
            penalties = [penalty for penalty, _ in ridge_sweep[variant]]
            values = [scores[group][metric_index] for _, scores in ridge_sweep[variant]]
            ax.plot(penalties, values, style, marker='o', ms=3.5, lw=1.4,
                    color=color, label=label)
        ax.set_xscale('log')
        ax.axvline(1e5, color='k', linestyle=':', lw=0.9)
        ax.set_xlabel(r'ridge penalty $\mu$')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)


def plot_knn_sweep(ax_r2, ax_rmse):
    curves = [
        ('bank_off', '-',  COLORS['bank'], 'k-NN, OFF bank (17,568 clean windows)'),
        ('bank_on',  '--', COLORS['bank'], 'k-NN, ON bank'),
        ('cal_on',   '-.', COLORS['cal'],  'k-NN, ON calibration (10 trials)'),
    ]
    for ax, metric_index, ylabel in [
            (ax_r2, 1, 'validation R2'),
            (ax_rmse, 2, 'validation RMSE (cm/s)')]:
        for name, style, color, label in curves:
            neighbors = [row[0] for row in knn_sweep[name]]
            values = [row[metric_index] for row in knn_sweep[name]]
            ax.plot(neighbors, values, style, marker='o', ms=3.5, lw=1.4,
                    color=color, label=label)
        ax.set_xscale('log')
        ax.axvline(200, color='k', linestyle=':', lw=0.9)
        ax.set_xlabel('number of neighbours k')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)


print('Ridge mu sweep')
ridge_sweep = {}
for variant, label in [('export_none', 'raw'), ('parrm_none', 'parrm')]:
    train_features, train_velocity = utils.stack_session_bin_rows(
        utils.STIMULATION_OFF_TRAINING_SESSIONS, 'train', variant, LAGS)
    validation_sets = load_validation_sets(variant)
    rows = []
    for penalty in utils.RIDGE_PENALTIES:
        model = utils.RidgeRegressor(penalty).fit(train_features, train_velocity)
        rows.append((penalty, score_per_session(model, validation_sets)))
        print(label, penalty, rows[-1][1])
    ridge_sweep[label] = rows

print('KNN neighbour sweep')
bank_features, bank_velocity = utils.stack_session_bin_rows(
    utils.STIMULATION_OFF_TRAINING_SESSIONS, 'train', 'export_none', LAGS)
val_off_features, val_off_velocity = utils.stack_session_bin_rows(VAL_SESSIONS_OFF, 'query', 'export_none', LAGS)
val_on_features, val_on_velocity = utils.stack_session_bin_rows(VAL_SESSIONS_ON, 'query', 'export_none', LAGS)
calibration = utils.SPLITS['calibration']
calibration_rows = [
    utils.load_calibration_bin_rows(session,
                                    calibration[session]['subsets'][str(utils.CALIBRATION_TUNE_TRIALS)][0],
                                    calibration[session]['pool'], 'export_none', LAGS)
    for session in VAL_SESSIONS_ON]
calibration_features, calibration_velocity = [np.concatenate(part) for part in zip(*calibration_rows)]

knn_sweep = {'bank_off': [], 'bank_on': [], 'cal_on': []}
for neighbors in utils.KNN_NEIGHBOR_GRID:
    for name, fit_features, fit_velocity, val_features, val_velocity in [
            ('bank_off', bank_features, bank_velocity, val_off_features, val_off_velocity),
            ('bank_on', bank_features, bank_velocity, val_on_features, val_on_velocity),
            ('cal_on', calibration_features, calibration_velocity, val_on_features, val_on_velocity)]:
        prediction = utils.KNNRegressor(neighbors).fit(fit_features, fit_velocity).predict(val_features)
        r2, rmse = score_r2_rmse(val_velocity, prediction)
        knn_sweep[name].append((neighbors, r2, rmse))
        print(name, neighbors, r2, rmse)

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), facecolor='white')
plot_ridge_sweep(axes[0], axes[1])
fig.suptitle('Ridge regression: $\\mu$ sweep (2,800 causal features)',
             fontsize=13, weight='bold')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.055),
           ncol=2, fontsize=7, frameon=False)
fig.text(0.5, 0.008,
         'Selection uses mean validation R2; the dotted line is the selected $\\mu = 10^5$. '
         'PARRM and raw OFF curves overlap.',
         ha='center', va='bottom', fontsize=7.5, color='#5c6670')
fig.tight_layout(rect=[0, 0.16, 1, 0.95])
fig.savefig(ROOT / 'figures' / 'output' / 'fig_ridge_mu_sweep.png', dpi=180, facecolor='white')
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), facecolor='white')
plot_knn_sweep(axes[0], axes[1])
fig.suptitle('k-NN: neighbour-count sweep (distance-weighted, 2,800 causal features)',
             fontsize=13, weight='bold')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.055),
           ncol=3, fontsize=7, frameon=False)
fig.text(0.5, 0.008,
         'Selection uses mean validation R2; the dotted line is k = 200 for the OFF bank.',
         ha='center', va='bottom', fontsize=7.5, color='#5c6670')
fig.tight_layout(rect=[0, 0.16, 1, 0.95])
fig.savefig(ROOT / 'figures' / 'output' / 'fig_knn_neighbor_sweep.png', dpi=180, facecolor='white')
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), facecolor='white')
plot_ridge_sweep(axes[0, 0], axes[0, 1])
plot_knn_sweep(axes[1, 0], axes[1, 1])
axes[0, 0].set_title('Ridge regression: $\\mu$ sweep', fontsize=10)
axes[0, 1].set_title('Ridge regression: $\\mu$ sweep', fontsize=10)
axes[1, 0].set_title('k-NN: neighbour sweep', fontsize=10)
axes[1, 1].set_title('k-NN: neighbour sweep', fontsize=10)
axes[0, 0].legend(fontsize=5.6, frameon=True, framealpha=0.9, loc='upper left')
axes[1, 0].legend(fontsize=5.6, frameon=True, framealpha=0.9, loc='upper left')
fig.suptitle('Hyperparameter sweeps: Ridge and k-NN', fontsize=14, weight='bold')
fig.tight_layout(rect=[0, 0.04, 1, 0.95])
fig.savefig(ROOT / 'figures' / 'output' / 'fig_parameter_sweeps.png', dpi=180, facecolor='white')
plt.close(fig)

print('wrote figures/output/fig_ridge_mu_sweep.png')
print('wrote figures/output/fig_knn_neighbor_sweep.png')
print('wrote figures/output/fig_parameter_sweeps.png')
