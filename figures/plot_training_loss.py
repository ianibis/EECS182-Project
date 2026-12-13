"""Training-loss curves for the gradient-trained baseline decoders.

Ridge is closed-form and k-NN is non-parametric, so neither has an iterative
training loss. The four panels cover the models that do: MLP, GRU, EEGNet, and
EEGNet with frequency augmentation. Reads results/training_logs/*_seed*.json.
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, 'results', 'training_logs')
FIGDIR = os.path.join(ROOT, 'reports', 'figures')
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


def load_curves(prefix):
    curves = []
    for seed in SEEDS:
        with open(os.path.join(LOGS, f'{prefix}_seed{seed}.json')) as handle:
            log = json.load(handle)['training_log']
        curves.append((np.array([row['epoch'] for row in log], float),
                       np.array([row['train_loss'] for row in log], float)))
    return curves


def summarise(curves):
    n = min(len(loss) for _, loss in curves)
    epochs = curves[0][0][:n]
    losses = np.array([loss[:n] for _, loss in curves])
    return epochs, losses.mean(axis=0), losses.std(axis=0, ddof=1), losses


fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), facecolor='white')
for ax, (prefix, title, short, color) in zip(axes.ravel(), MODELS):
    curves = load_curves(prefix)
    epochs, mean, sd, losses = summarise(curves)
    for run_epochs, run_loss in curves:
        ax.plot(run_epochs, run_loss, color=color, lw=0.7, alpha=0.28)
    ax.plot(epochs, mean, color='black', lw=2.0)
    ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('training epoch')
    ax.set_ylabel('training loss (masked MSE, (cm/s)$^2$)')
    ax.grid(alpha=0.25)
    ax.set_xlim(0, epochs[-1])
    final = mean[-1]
    ax.annotate(f'final mean {final:,.0f}', xy=(epochs[-1], final),
                xytext=(-4, 10), textcoords='offset points', ha='right',
                fontsize=7, color='black')
    handles = [
        Line2D([0], [0], color=color, lw=0.9, alpha=0.55),
        Line2D([0], [0], color='black', lw=2.0),
        Patch(facecolor=color, alpha=0.25, edgecolor='none'),
    ]
    ax.legend(handles,
              [f'{short}: individual random seeds',
               f'{short}: random-seed mean', f'{short}: +/- 1 SD'],
              fontsize=5.8, frameon=False, loc='upper right')

fig.suptitle('Training loss by model (five random seeds)', fontsize=13, weight='bold')
fig.text(0.5, 0.012,
         'Ridge (closed-form) and k-NN (non-parametric) have no iterative training loss.\n'
         'GRU logs are the archived 128-unit run; the 256-unit model has no saved epoch log. '
         'Validation sweeps are in the ridge and k-NN sweep figures.',
         ha='center', va='bottom', fontsize=7.2, color='#5c6670')
fig.tight_layout(rect=[0, 0.08, 1, 0.93])
fig.savefig(os.path.join(FIGDIR, 'fig_training_loss.png'), dpi=180,
            facecolor='white')
plt.close(fig)
print('wrote', os.path.join(FIGDIR, 'fig_training_loss.png'))
