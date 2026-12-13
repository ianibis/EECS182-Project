"""Plot the ridge-mu and KNN neighbour sweeps with R2 and RMSE."""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

sys.path.insert(0, os.path.join(ROOT, "task4"))
import utils as U

COLORS = {'raw': '#2f5d8a', 'parrm': '#d9772a', 'bank': '#2f7d5c', 'cal': '#7b4fa3'}
LAGS = 9


def metrics(y, yhat, valid):
    """Return mean R2 and RMSE over valid bins."""
    err = (y - yhat)[valid]
    return float(U.mean_r2(y, yhat, valid)), float(np.sqrt(np.mean(err ** 2)))


SESSIONS_OFF = U.sessions_in_split('val', 0)
SESSIONS_ON = U.sessions_in_split('val', 1)


def validation_sets(variant):
    return {
        'off': [U.valid_bin_rows(U.load_split_dataset(s, 'query', variant, LAGS))
                for s in SESSIONS_OFF],
        'on': [U.valid_bin_rows(U.load_split_dataset(s, 'query', variant, LAGS))
               for s in SESSIONS_ON],
    }


def score_model(model, sets):
    scores = {'off': [], 'on': []}
    for group, pairs in sets.items():
        for X, y in pairs:
            r2, rmse = metrics(y, model.predict(X), np.ones(len(y), bool))
            scores[group].append((r2, rmse))
    return {group: (float(np.mean([v[0] for v in values])),
                    float(np.mean([v[1] for v in values])))
            for group, values in scores.items()}


print('Ridge mu sweep')
ridge = {}
for variant, label in [('export_none', 'raw'), ('parrm_none', 'parrm')]:
    X_train, y_train = U.stack_session_bin_rows(U.STIMULATION_OFF_TRAINING_SESSIONS, 'train', variant, LAGS)
    sets = validation_sets(variant)
    rows = []
    for mu in U.RIDGE_PENALTIES:
        model = U.RidgeRegressor(mu).fit(X_train, y_train)
        rows.append((mu, score_model(model, sets)))
        print(label, mu, rows[-1][1])
    ridge[label] = rows


print('KNN neighbour sweep')
X_bank, y_bank = U.stack_session_bin_rows(U.STIMULATION_OFF_TRAINING_SESSIONS, 'train', 'export_none', LAGS)
X_val_off, y_val_off = U.stack_session_bin_rows(SESSIONS_OFF, 'query', 'export_none', LAGS)
X_val_on, y_val_on = U.stack_session_bin_rows(SESSIONS_ON, 'query', 'export_none', LAGS)
calibration = U.SPLITS['calibration']
cal = [U.load_calibration_bin_rows(s, calibration[s]['subsets'][str(U.CALIBRATION_TUNE_TRIALS)][0],
                                      calibration[s]['pool'], 'export_none', LAGS)
       for s in SESSIONS_ON]
X_cal, y_cal = [np.concatenate(part) for part in zip(*cal)]

knn = {'bank_off': [], 'bank_on': [], 'cal_on': []}
for k in U.KNN_NEIGHBOR_GRID:
    for name, X_bank_part, y_bank_part, X_val, y_val in [
            ('bank_off', X_bank, y_bank, X_val_off, y_val_off),
            ('bank_on', X_bank, y_bank, X_val_on, y_val_on),
            ('cal_on', X_cal, y_cal, X_val_on, y_val_on)]:
        yhat = U.KNNRegressor(k).fit(X_bank_part, y_bank_part).predict(X_val)
        r2, rmse = metrics(y_val, yhat, np.ones(len(y_val), bool))
        knn[name].append((k, r2, rmse))
        print(name, k, r2, rmse)

# ---------------------------------------------------------------- plotting helpers
def plot_ridge(ax_r2, ax_rmse):
    """Ridge-mu sweep, split by feature variant and validation split."""
    rows = [
        ('raw',   'off', '-',  COLORS['raw'],   'Ridge, raw features - OFF validation'),
        ('raw',   'on',  '--', COLORS['raw'],   'Ridge, raw features - ON validation'),
        ('parrm', 'off', '-',  COLORS['parrm'], 'Ridge, PARRM features - OFF validation'),
        ('parrm', 'on',  '--', COLORS['parrm'], 'Ridge, PARRM features - ON validation'),
    ]
    for ax, metric_index, ylabel in [
            (ax_r2, 0, 'validation R2'),
            (ax_rmse, 1, 'validation RMSE (cm/s)')]:
        for variant, group, style, color, label in rows:
            xs = [row[0] for row in ridge[variant]]
            ys = [row[1][group][metric_index] for row in ridge[variant]]
            ax.plot(xs, ys, style, marker='o', ms=3.5, lw=1.4,
                    color=color, label=label)
        ax.set_xscale('log')
        ax.axvline(1e5, color='k', linestyle=':', lw=0.9)
        ax.set_xlabel(r'ridge penalty $\mu$')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)


def plot_knn(ax_r2, ax_rmse):
    """KNN neighbour sweep, split by the bank the neighbours come from."""
    rows = [
        ('bank_off', '-',  COLORS['bank'], 'k-NN, OFF bank (17,568 clean windows)'),
        ('bank_on',  '--', COLORS['bank'], 'k-NN, ON bank'),
        ('cal_on',   '-.', COLORS['cal'],  'k-NN, ON calibration (10 trials)'),
    ]
    for ax, metric_index, ylabel in [
            (ax_r2, 1, 'validation R2'),
            (ax_rmse, 2, 'validation RMSE (cm/s)')]:
        for name, style, color, label in rows:
            xs = [row[0] for row in knn[name]]
            ys = [row[metric_index] for row in knn[name]]
            ax.plot(xs, ys, style, marker='o', ms=3.5, lw=1.4,
                    color=color, label=label)
        ax.set_xscale('log')
        ax.axvline(200, color='k', linestyle=':', lw=0.9)
        ax.set_xlabel('number of neighbours k')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)


# ---------------------------------------------------------------- separate figures
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), facecolor='white')
plot_ridge(axes[0], axes[1])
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
fig.savefig('reports/figures/fig_ridge_mu_sweep.png', dpi=180, facecolor='white')
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), facecolor='white')
plot_knn(axes[0], axes[1])
fig.suptitle('k-NN: neighbour-count sweep (distance-weighted, 2,800 causal features)',
             fontsize=13, weight='bold')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.055),
           ncol=3, fontsize=7, frameon=False)
fig.text(0.5, 0.008,
         'Selection uses mean validation R2; the dotted line is k = 200 for the OFF bank.',
         ha='center', va='bottom', fontsize=7.5, color='#5c6670')
fig.tight_layout(rect=[0, 0.16, 1, 0.95])
fig.savefig('reports/figures/fig_knn_neighbor_sweep.png', dpi=180, facecolor='white')
plt.close(fig)

# ---------------------------------------------------------------- combined figure (backwards compatible)
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), facecolor='white')
plot_ridge(axes[0, 0], axes[0, 1])
plot_knn(axes[1, 0], axes[1, 1])
axes[0, 0].set_title('Ridge regression: $\\mu$ sweep', fontsize=10)
axes[0, 1].set_title('Ridge regression: $\\mu$ sweep', fontsize=10)
axes[1, 0].set_title('k-NN: neighbour sweep', fontsize=10)
axes[1, 1].set_title('k-NN: neighbour sweep', fontsize=10)
axes[0, 0].legend(fontsize=5.6, frameon=True, framealpha=0.9, loc='upper left')
axes[1, 0].legend(fontsize=5.6, frameon=True, framealpha=0.9, loc='upper left')
fig.suptitle('Hyperparameter sweeps: Ridge and k-NN', fontsize=14, weight='bold')
fig.tight_layout(rect=[0, 0.04, 1, 0.95])
fig.savefig('reports/fig_parameter_sweeps.png', dpi=180, facecolor='white')
plt.close(fig)

print('wrote reports/figures/fig_ridge_mu_sweep.png')
print('wrote reports/figures/fig_knn_neighbor_sweep.png')
print('wrote reports/fig_parameter_sweeps.png')
