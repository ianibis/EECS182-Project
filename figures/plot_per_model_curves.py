"""Per-model training curves: training loss and validation R2, five random seeds.

One two-panel figure per gradient-trained model, so each decoder section can
carry its own convergence evidence. Ridge and k-NN have no iterative curve.
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, 'results', 'training_logs')
FIGDIR = os.path.join(ROOT, 'reports', 'figures')
SEEDS = [0, 1, 2, 3, 4]

MODELS = [
    ('mlp', 'fig_curves_mlp.png',
     'MLP (2,800 -> 32 -> 16 -> 2; 90,194 parameters)', 'MLP', '#d62728'),
    ('gru', 'fig_curves_gru.png',
     'GRU (archived 128-unit run; 157,698 parameters)', 'GRU (128-unit)', '#9467bd'),
    ('eegnet', 'fig_curves_eegnet.png',
     'EEGNet (causal; 5,922 parameters)', 'EEGNet', '#8c564b'),
    ('eegnet_synthetic_frequencies', 'fig_curves_eegnet_fa.png',
     'EEGNet + frequency augmentation (5,922 parameters)',
     'EEGNet+FA', '#d9772a'),
]

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})


def load(prefix, key):
    curves = []
    for seed in SEEDS:
        with open(os.path.join(LOGS, f'{prefix}_seed{seed}.json')) as handle:
            log = json.load(handle)['training_log']
        curves.append((np.array([row['epoch'] for row in log], float),
                       np.array([row[key] for row in log], float)))
    return curves


def summarise(curves):
    n = max(len(values) for _, values in curves)
    epochs = np.arange(1, n + 1, dtype=float)
    values = np.full((len(curves), n), np.nan)
    for index, (_, run_values) in enumerate(curves):
        values[index, :len(run_values)] = run_values
    mean = np.nanmean(values, axis=0)
    count = np.sum(~np.isnan(values), axis=0)
    sd = np.zeros_like(mean)
    sd[count > 1] = np.nanstd(values[:, count > 1], axis=0, ddof=1)
    return epochs, mean, sd


def panel(ax, curves, color, short, ylabel, title, mark_best=False):
    epochs, mean, sd = summarise(curves)
    for run_epochs, run_values in curves:
        ax.plot(run_epochs, run_values, color=color, lw=0.8, alpha=0.30)
    ax.plot(epochs, mean, color='black', lw=2.0)
    ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.16, lw=0)
    if mark_best:
        dots = []
        for run_epochs, run_values in curves:
            index = int(np.nanargmax(run_values))
            dots.append((run_epochs[index], run_values[index]))
        ax.plot([dot[0] for dot in dots], [dot[1] for dot in dots], 'o', ms=4.4,
                color='#c62828', ls='none', zorder=4)
        ax.axhline(0, color='black', lw=0.8, ls=':')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('training epoch')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, epochs[-1])


for prefix, filename, title, short, color in MODELS:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), facecolor='white')
    panel(axes[0], load(prefix, 'train_loss'), color, short,
          'training loss (masked MSE, (cm/s)$^2$)', '(a) training loss')
    panel(axes[1], load(prefix, 'val_r2'), color, short,
          'validation $R^2$', '(b) validation $R^2$', mark_best=True)
    handles = [
        Line2D([0], [0], color=color, lw=0.9, alpha=0.55),
        Line2D([0], [0], color='black', lw=2.0),
        Patch(facecolor=color, alpha=0.16, edgecolor='none'),
    ]
    labels = [f'{short}: individual random seeds', f'{short}: random-seed mean',
              f'{short}: $\\pm1$ SD']
    handles.append(Line2D([0], [0], color='#c62828', marker='o', ls='none', ms=4.5))
    labels.append(f'{short}: kept checkpoint')
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=11, weight='bold')
    fig.tight_layout(rect=[0, 0.14, 1, 0.93])
    fig.savefig(os.path.join(FIGDIR, filename), dpi=180, facecolor='white')
    plt.close(fig)
    print('wrote', os.path.join(FIGDIR, filename))
