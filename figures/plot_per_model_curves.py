import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / 'task4' / 'training_logs'
FIGURE_DIR = ROOT / 'reports' / 'figures'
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


def load_curves(method, metric):
    curves = []
    for seed in SEEDS:
        log = json.loads((LOG_DIR / f'{method}_seed{seed}.json').read_text())['training_log']
        curves.append((np.array([row['epoch'] for row in log], float),
                       np.array([row[metric] for row in log], float)))
    return curves


def summarise_curves(curves):
    epoch_count = max(len(values) for _, values in curves)
    epochs = np.arange(1, epoch_count + 1, dtype=float)
    padded = np.full((len(curves), epoch_count), np.nan)
    for row, (_, values) in enumerate(curves):
        padded[row, :len(values)] = values
    mean = np.nanmean(padded, axis=0)
    seeds_running = np.sum(~np.isnan(padded), axis=0)
    sd = np.zeros_like(mean)
    sd[seeds_running > 1] = np.nanstd(padded[:, seeds_running > 1], axis=0, ddof=1)
    return epochs, mean, sd


def plot_panel(ax, curves, color, ylabel, title, mark_best=False):
    epochs, mean, sd = summarise_curves(curves)
    for run_epochs, run_values in curves:
        ax.plot(run_epochs, run_values, color=color, lw=0.8, alpha=0.30)
    ax.plot(epochs, mean, color='black', lw=2.0)
    ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.16, lw=0)
    if mark_best:
        best = [(run_epochs[np.nanargmax(run_values)], np.nanmax(run_values))
                for run_epochs, run_values in curves]
        ax.plot([epoch for epoch, _ in best], [value for _, value in best], 'o', ms=4.4,
                color='#c62828', ls='none', zorder=4)
        ax.axhline(0, color='black', lw=0.8, ls=':')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('training epoch')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, epochs[-1])


for method, filename, title, short_name, color in MODELS:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), facecolor='white')
    plot_panel(axes[0], load_curves(method, 'train_loss'), color,
               'training loss (masked MSE, (cm/s)$^2$)', '(a) training loss')
    plot_panel(axes[1], load_curves(method, 'val_r2'), color,
               'validation $R^2$', '(b) validation $R^2$', mark_best=True)
    handles = [
        Line2D([0], [0], color=color, lw=0.9, alpha=0.55),
        Line2D([0], [0], color='black', lw=2.0),
        Patch(facecolor=color, alpha=0.16, edgecolor='none'),
        Line2D([0], [0], color='#c62828', marker='o', ls='none', ms=4.5),
    ]
    labels = [f'{short_name}: individual random seeds', f'{short_name}: random-seed mean',
              f'{short_name}: $\\pm1$ SD', f'{short_name}: kept checkpoint']
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=11, weight='bold')
    fig.tight_layout(rect=[0, 0.14, 1, 0.93])
    output = FIGURE_DIR / filename
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)
    print('wrote', output)
