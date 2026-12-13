import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / 'task4' / 'training_logs'
OUTPUT = ROOT / 'reports' / 'figures' / 'fig_validation_r2.png'
SEEDS = [0, 1, 2, 3, 4]

MODELS = [
    ('mlp', 'MLP (2,800 -> 32 -> 16 -> 2)', 'MLP', '#d62728'),
    ('gru', 'GRU (128-unit archived run, 157,698 parameters)', 'GRU (128-unit)', '#9467bd'),
    ('eegnet', 'EEGNet (causal, 5,922 parameters)', 'EEGNet', '#8c564b'),
    ('eegnet_synthetic_frequencies',
     'EEGNet + frequency augmentation (causal, 5,922 parameters)',
     'EEGNet + frequency augmentation', '#d9772a'),
]

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})


def load_r2_curves(method):
    curves, best = [], []
    for seed in SEEDS:
        log = json.loads((LOG_DIR / f'{method}_seed{seed}.json').read_text())['training_log']
        epochs = np.array([row['epoch'] for row in log], float)
        r2 = np.array([row['val_r2'] for row in log], float)
        curves.append((epochs, r2))
        best.append((epochs[np.argmax(r2)], r2.max()))
    return curves, best


def summarise_padded(curves):
    epoch_count = max(len(r2) for _, r2 in curves)
    epochs = np.arange(1, epoch_count + 1, dtype=float)
    padded = np.full((len(curves), epoch_count), np.nan)
    for row, (_, r2) in enumerate(curves):
        padded[row, :len(r2)] = r2
    return epochs, np.nanmean(padded, axis=0), np.nanstd(padded, axis=0, ddof=1)


fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), facecolor='white')
for ax, (method, title, short_name, color) in zip(axes.ravel(), MODELS):
    curves, best = load_r2_curves(method)
    epochs, mean, sd = summarise_padded(curves)
    for run_epochs, run_r2 in curves:
        ax.plot(run_epochs, run_r2, color=color, lw=0.8, alpha=0.32)
    ax.plot(epochs, mean, color='black', lw=2.0)
    ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.16, lw=0)
    ax.plot([epoch for epoch, _ in best], [r2 for _, r2 in best], 'o', ms=4.2,
            color='#c62828', ls='none', zorder=4)
    ax.axhline(0, color='black', lw=0.8, ls=':')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('training epoch')
    ax.set_ylabel('validation $R^2$')
    ax.grid(alpha=0.25)
    ax.set_xlim(0, epochs[-1])

handles = [
    Line2D([0], [0], color='#6b7280', lw=0.9, alpha=0.55),
    Line2D([0], [0], color='black', lw=2.0),
    Patch(facecolor='#6b7280', alpha=0.16, edgecolor='none'),
    Line2D([0], [0], color='#c62828', marker='o', ls='none', ms=4.5),
]
fig.legend(handles, ['individual random seeds', 'random-seed mean',
                     r'random-seed $\pm1$ SD', 'kept checkpoint'],
           loc='lower center', ncol=4, fontsize=7, frameon=False,
           bbox_to_anchor=(0.5, 0.055))
fig.suptitle('Validation $R^2$ by model (five random seeds)', fontsize=13, weight='bold')
fig.text(0.5, 0.012,
         'Early stopping monitors these curves, not training loss. Ridge and k-NN have no '
         'iterative validation curve.\n'
         'GRU logs are the archived 128-unit run; the 256-unit sweep selected epoch 5.',
         ha='center', va='bottom', fontsize=7.2, color='#5c6670')
fig.tight_layout(rect=[0, 0.13, 1, 0.93])
fig.savefig(OUTPUT, dpi=180, facecolor='white')
plt.close(fig)
print('wrote', OUTPUT)
