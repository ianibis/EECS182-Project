import json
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

OUT = ROOT / 'reports' / 'baselines' / 'diagnostics'
CHECKPOINTS = ROOT / 'task4' / 'checkpoints'
SESSION = 'Butters-250616-102124'
METHODS = ['Ridge', 'KNN', 'MLP', 'GRU', 'EEGNet']
COLORS = {'Ridge': '#1f77b4', 'KNN': '#2ca02c', 'MLP': '#d62728',
          'GRU': '#9467bd', 'EEGNet': '#8c564b'}

OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 160, 'savefig.bbox': 'tight'})


def to_trial_grid(bin_values, valid_bins):
    grid = np.full((*valid_bins.shape, 2), np.nan)
    grid[valid_bins] = bin_values
    return grid


lagged_query = utils.load_split_dataset(SESSION, 'query', 'export_none', 9)
query_features, query_velocity = utils.valid_bin_rows(lagged_query)
tabular_valid = lagged_query['valid_bins']

ridge = np.load(CHECKPOINTS / 'ridge_raw.npz')
ridge_prediction = query_features @ ridge['coefficients'] + ridge['intercept']

bank_features, bank_velocity = utils.stack_session_bin_rows(
    utils.STIMULATION_OFF_TRAINING_SESSIONS, 'train', 'export_none', 9)
knn_prediction = utils.KNNRegressor(100).fit(bank_features, bank_velocity).predict(query_features)

mlp = utils.MLPRegressor(query_features.shape[1])
mlp.load_state_dict(torch.load(CHECKPOINTS / 'mlp_seed0.pt', map_location='cpu'))
mlp.eval()
mlp_prediction = utils.predict(mlp, query_features)

sequence_query = utils.load_split_dataset(SESSION, 'query', 'export_none', 0)
gru_valid = sequence_query['valid_bins']
gru = utils.GRURegressor(sequence_query['features'].shape[-1])
gru.load_state_dict(torch.load(CHECKPOINTS / 'gru_seed0.pt', map_location='cpu'))
gru.eval()
gru_prediction = utils.predict_trial_bins(gru, sequence_query)[gru_valid]

lfp_query = utils.load_lfp_split(SESSION, 'query')
eegnet_valid = lfp_query['valid_bins']
eegnet = utils.load_eegnet_checkpoint('task4_2_eegnet_seed0')
eegnet_prediction = utils.predict_trial_bins(eegnet, lfp_query)[eegnet_valid]

predictions = {
    'Ridge': (query_velocity, ridge_prediction, tabular_valid),
    'KNN': (query_velocity, knn_prediction, tabular_valid),
    'MLP': (query_velocity, mlp_prediction, tabular_valid),
    'GRU': (sequence_query['targets'][gru_valid], gru_prediction, gru_valid),
    'EEGNet': (lfp_query['targets'][eegnet_valid], eegnet_prediction, eegnet_valid),
}

results = pd.concat([pd.read_parquet(path) for path in
                     sorted((ROOT / 'task4_results' / 'baselines').glob('results_*.parquet'))],
                    ignore_index=True)
rows = []
for method, label in [('ridge_raw_off', 'Ridge raw, no adapt'), ('ridge_parrm_off', 'Ridge PARRM, no adapt'),
                      ('ridge_raw_refit', 'Ridge raw, refit k=20'), ('ridge_parrm_refit', 'Ridge PARRM, refit k=20'),
                      ('knn_off', 'k-NN, OFF bank'), ('knn_incontext', 'k-NN, in-context k=20'),
                      ('mlp', 'MLP (random seed 0)'), ('gru', 'GRU (128-unit archived)'), ('eegnet', 'EEGNet (single-random-seed mean)')]:
    method_results = results[results.method == method]
    if method in ('ridge_raw_refit', 'ridge_parrm_refit', 'knn_incontext'):
        method_results = method_results[method_results.k == 20]
    for frequency in (3, 20):
        rows.append((label, frequency, method_results[method_results.am_freq == frequency].r2_ave.mean()))
bars = pd.DataFrame(rows, columns=['method', 'freq', 'r2'])
labels = bars.method.unique()
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for offset, frequency in enumerate((3, 20)):
    r2_values = [bars[(bars.method == label) & (bars.freq == frequency)].r2.iloc[0] for label in labels]
    ax.bar(x + (offset - 0.5) * 0.38, r2_values, 0.38, label=f'{frequency} Hz')
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha='right')
ax.set_ylabel('R²'); ax.legend(); ax.set_title('Baseline decoders: R² on stimulated query bins')
fig.savefig(OUT / '01_method_comparison.png'); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.7), sharey=True)
for ax, (log_name, method, title) in zip(axes, [('mlp', 'MLP', 'MLP (32-16)'),
                                                ('gru', 'GRU', 'GRU (128-unit archived)'),
                                                ('eegnet', 'EEGNet', 'EEGNet (causal, 5,922)')]):
    with open(ROOT / 'task4' / 'training_logs' / f'{log_name}_seed0.json') as file:
        training = json.load(file)
    epochs = [row['epoch'] for row in training['training_log']]
    val_r2 = [row['val_r2'] for row in training['training_log']]
    ax.plot(epochs, val_r2, color=COLORS[method])
    ax.axvline(training['best_epoch'], color='k', ls='--', lw=0.8)
    ax.set_title(title); ax.set_xlabel('epoch')
axes[0].set_ylabel('validation R2')
fig.suptitle('Validation R2 by model (one random seed)', y=1.02)
fig.tight_layout()
fig.savefig(OUT / '02_training_curves.png'); plt.close(fig)

# 10 lag bins x 35 channels x 8 features x 2 outputs
ridge_weights = np.abs(ridge['coefficients'].reshape(10, 35, 8, 2)).sum(axis=1)
bands = ['LMP', '1-4', '4-8', '8-13', '13-30', '30-50', '70-110', '130-200']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
for output, ax in enumerate(axes):
    image = ax.imshow(ridge_weights[:, :, output].T, aspect='auto', cmap='magma')
    ax.set_yticks(range(8)); ax.set_yticklabels(bands)
    ax.set_xticks(range(10)); ax.set_xticklabels([str(lag) for lag in range(10)])
    ax.set_xlabel('lag bin'); ax.set_title(f'Ridge weights, {("vx", "vy")[output]}')
fig.colorbar(image, ax=axes, shrink=0.8)
fig.suptitle('Ridge weights (raw features, 9 lags, 2,800 features)')
fig.savefig(OUT / '03_ridge_weights.png'); plt.close(fig)

val_sessions = utils.sessions_in_split('val', 1)
val_features, val_velocity = utils.stack_session_bin_rows(val_sessions, 'query', 'export_none', 9)
calibration = utils.SPLITS['calibration']
calibration_rows = [utils.load_calibration_bin_rows(session, calibration[session]['subsets']['10'][0],
                                                    calibration[session]['pool'], 'export_none', 9)
                    for session in val_sessions]
calibration_features, calibration_velocity = [np.concatenate(part) for part in zip(*calibration_rows)]
bank_scores, calibration_scores = [], []
for neighbors in utils.KNN_NEIGHBOR_GRID:
    bank_scores.append(utils.mean_r2(val_velocity, utils.KNNRegressor(neighbors).fit(
        bank_features, bank_velocity).predict(val_features)))
    calibration_scores.append(utils.mean_r2(val_velocity, utils.KNNRegressor(neighbors).fit(
        calibration_features, calibration_velocity).predict(val_features)))
fig, ax = plt.subplots(figsize=(4.2, 2.4))
ax.plot(utils.KNN_NEIGHBOR_GRID, bank_scores, 'o-', label='stim-off bank')
ax.plot(utils.KNN_NEIGHBOR_GRID, calibration_scores, 'o-', label='k=10 calibration')
ax.set_xscale('log'); ax.set_xlabel('neighbors'); ax.set_ylabel('validation R2')
ax.legend(); ax.set_title('k-NN neighbour sweep (distance-weighted, 2,800 features)')
fig.savefig(OUT / '04_knn_neighbors.png'); plt.close(fig)

fig, axes = plt.subplots(len(METHODS), 2, figsize=(7.2, 9), sharex=True, sharey=True)
fig.subplots_adjust(hspace=0.35)
for row, name in enumerate(METHODS):
    measured, predicted, _ = predictions[name]
    for output, ax in enumerate(axes[row]):
        ax.scatter(measured[:, output], predicted[:, output], s=4, alpha=0.25, color=COLORS[name])
        limits = [np.nanmin(measured[:, output]), np.nanmax(measured[:, output])]
        ax.plot(limits, limits, 'k--', lw=0.7)
        ax.set_title(f'{name} {"vx" if output == 0 else "vy"} '
                     f'R2={utils.r2_per_target(measured, predicted)[output]:.3f}')
        if output == 0: ax.set_ylabel('predicted')
        if row == len(METHODS) - 1: ax.set_xlabel('measured')
fig.suptitle(f'Prediction scatter, held-out query bins, session {SESSION}')
fig.savefig(OUT / '05_prediction_scatter.png'); plt.close(fig)

fully_valid_trials = (tabular_valid & gru_valid & eegnet_valid).all(axis=1)
trial = int(np.flatnonzero(fully_valid_trials)[0]) if fully_valid_trials.any() else 0
seconds_from_go = np.arange(40) * 0.05 - 0.5
fig, axes = plt.subplots(1, 5, figsize=(10, 2.2), sharey=True)
for ax, name in zip(axes, METHODS):
    measured, predicted, valid = predictions[name]
    measured_trial = to_trial_grid(measured, valid)[trial]
    predicted_trial = to_trial_grid(predicted, valid)[trial]
    ax.plot(seconds_from_go, np.hypot(measured_trial[:, 0], measured_trial[:, 1]), 'k', lw=2, label='measured')
    ax.plot(seconds_from_go, np.hypot(predicted_trial[:, 0], predicted_trial[:, 1]),
            color=COLORS[name], lw=1.2, label='decoded')
    ax.set_title(name); ax.set_xlabel('s from go')
axes[0].set_ylabel('speed (cm/s)'); axes[0].legend(fontsize=6)
fig.suptitle(f'speed, session {SESSION}, trial {trial}', y=1.02)
fig.subplots_adjust(top=0.78)
fig.savefig(OUT / '06_trial_speed.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 2.6))
for name in METHODS:
    measured, predicted, _ = predictions[name]
    measured_speed = np.hypot(measured[:, 0], measured[:, 1])
    predicted_speed = np.hypot(predicted[:, 0], predicted[:, 1])
    edges = np.nanpercentile(measured_speed, [0, 25, 50, 75, 100])
    centers, errors = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        in_quartile = (measured_speed >= low) & (measured_speed <= high)
        if in_quartile.any():
            centers.append(np.nanmean(measured_speed[in_quartile]))
            errors.append(np.nanmean(predicted_speed[in_quartile] - measured_speed[in_quartile]))
    ax.plot(centers, errors, 'o-', color=COLORS[name], label=name)
ax.axhline(0, color='k', lw=0.7)
ax.set_xlabel('measured speed (cm/s)'); ax.set_ylabel('mean decoded - measured')
ax.legend(fontsize=6); ax.set_title('Speed compression by decoder')
fig.savefig(OUT / '07_error_vs_speed.png'); plt.close(fig)

eegnet_state = torch.load(CHECKPOINTS / 'task4_2_eegnet_seed0.pt', map_location='cpu')
fig, axes = plt.subplots(1, 3, figsize=(10, 2.5))
temporal_kernels = eegnet_state['layers.3.weight'].squeeze().numpy()
axes[0].plot(temporal_kernels.T, lw=0.7); axes[0].set_title('EEGNet temporal kernels (8 x 500 ms)')
axes[0].set_xlabel('ms')
spatial_filters = eegnet_state['layers.5.parametrizations.weight.original'].squeeze().numpy()
spatial_limit = np.abs(spatial_filters).max()
image = axes[1].imshow(spatial_filters, aspect='auto', cmap='RdBu_r', vmin=-spatial_limit, vmax=spatial_limit)
axes[1].set_title('EEGNet spatial filters (16 x 35)'); axes[1].set_xlabel('channel')
output_weights = eegnet_state['layers.17.conv_classifier.weight'].squeeze().numpy()
output_limit = np.abs(output_weights).max()
axes[2].imshow(output_weights, aspect='auto', cmap='RdBu_r', vmin=-output_limit, vmax=output_limit)
axes[2].set_title('EEGNet output weights (2 x 16)'); axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(['vx', 'vy'])
fig.colorbar(image, ax=axes[1], shrink=0.8)
fig.savefig(OUT / '08_eegnet_filters.png'); plt.close(fig)

print('wrote', OUT)
