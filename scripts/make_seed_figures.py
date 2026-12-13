"""Plots for 4.2.3 (and the frequencies appendix): validation curves and the seed spread.

Replaces the old ambiguous two-panel "baseline / synthetic frequencies" figure, which mixed
the frequencies experiment into the seeds section. Now:
  fig_val_curves.png   -- two panels, validation R2 after every training epoch:
      left  = the five stimulation-off baseline runs
      right = the five synthetic-frequency-augmented (frequency-augmented, evaluated on stimulation-on trials) runs, with the
              stimulation-off mean as a dotted reference
  fig_synthetic_frequency_curves.png -- the same left-panel style for the five synthetic-frequency-augmented runs,
      used in the appendix where frequencies are actually introduced.

Writes both into reports/figures/.
"""

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, 'task4', 'training_logs')
FIGDIR = os.path.join(ROOT, 'reports', 'figures')
SEEDS = [0, 1, 2, 3, 4]
RUN_COLORS = ['#2f6fdb', '#e07b00', '#2e8b57', '#c62828', '#7b4fa8']

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False})


def load(method):
    curves, bests, dots = [], [], []
    for seed in SEEDS:
        d = json.load(open(os.path.join(LOGS, f'{method}_seed{seed}.json')))
        log = d['training_log']
        curves.append(([e['epoch'] for e in log], [e['val_r2'] for e in log]))
        bests.append(d['best_val_r2'])
        dots.append((d['best_epoch'], d['best_val_r2']))
    return curves, np.array(bests), dots


def mean_and_running(curves, window=5):
    """Seed mean at each common epoch, plus its trailing running average."""
    n = min(len(r2) for _, r2 in curves)
    epochs = np.asarray(curves[0][0][:n], dtype=float)
    mean = np.asarray([r2[:n] for _, r2 in curves], dtype=float).mean(axis=0)
    if len(mean) < window:
        return epochs, mean, np.array([]), np.array([])
    running = np.convolve(mean, np.ones(window) / window, mode='valid')
    return epochs, mean, epochs[window - 1:], running


def curves_panel(ax, curves, dots, bests, color, title, model_short, label_runs=False):
    # One colour per run when the runs are named in the legend; a shared colour keeps the
    # panel quiet when the legend is deliberately collapsed to a single "individual seeds".
    for index, (epochs, r2) in enumerate(curves):
        ax.plot(epochs, r2, lw=0.85,
                color=RUN_COLORS[index] if label_runs else color,
                alpha=0.8 if label_runs else 0.35,
                label=f'{model_short}, random seed {index}' if label_runs else
                      (f'{model_short} individual random seeds' if index == 0 else None))
    epochs, mean, run_epochs, running = mean_and_running(curves, 5)
    ax.plot(epochs, mean, lw=2.6, color='black', label=f'{model_short} random-seed mean (n=5)')
    if len(run_epochs):
        ax.plot(run_epochs, running, lw=1.4, color='#333333', ls='--',
                label=f'{model_short} 5-epoch running mean')
    ax.plot([dot[0] for dot in dots], [dot[1] for dot in dots], 'o', ms=4.5,
            color='#c62828', ls='none', label=f'{model_short} kept checkpoint')
    mean_best, sd = bests.mean(), bests.std(ddof=1)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel('training epoch')
    ax.set_xlim(0)
    return mean_best, sd


def val_curves_figure():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), sharey=True)

    curves, bests, dots = load('eegnet')
    mean, sd = bests.mean(), bests.std(ddof=1)
    curves_panel(axes[0], curves, dots, bests, '#2f5d8a',
                 '(a) EEGNet, stimulation-off', 'EEGNet', label_runs=True)
    axes[0].set_ylabel('validation R² (150 held-off clean trials)')

    frequency_curves, frequency_bests, frequency_dots = load('eegnet_synthetic_frequencies')
    curves_panel(axes[1], frequency_curves, frequency_dots, frequency_bests, '#d9772a',
                 '(b) EEGNet+FA, stimulation-on target', 'EEGNet+FA', label_runs=True)
    axes[1].axhline(mean, color='#2f5d8a', lw=1.1, ls=':',
                    label=f'EEGNet stimulation-off mean ({mean:.3f})')

    for ax in axes:
        ax.set_xlim(0, 105)
        ax.set_ylim(-0.01, 0.16)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color='#2f5d8a', lw=1.2),
        Line2D([0], [0], color='#d9772a', lw=1.2),
        Line2D([0], [0], color='black', lw=2.6),
        Line2D([0], [0], color='black', lw=1.4, ls='--'),
        Line2D([0], [0], color='#c62828', marker='o', ls='none', ms=5),
        Line2D([0], [0], color='#2f5d8a', lw=1.1, ls=':'),
    ]
    labels = [
        'EEGNet: random seeds 0-4',
        'EEGNet+FA: random seeds 0-4',
        'random-seed mean (each model)',
        '5-epoch running mean (each model)',
        'kept checkpoint (each model)',
        f'EEGNet stimulation-off mean ({mean:.3f})',
    ]
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=6.2,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.21, 1, 0.97))
    fig.savefig(os.path.join(FIGDIR, 'fig_val_curves.png'), dpi=150)
    plt.close(fig)
    return mean, sd


def synthetic_frequency_curves_figure():
    curves, bests, dots = load('eegnet_synthetic_frequencies')
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    mean, sd = curves_panel(ax, curves, dots, bests, '#d9772a',
                            'EEGNet + frequency augmentation: one colour per run', 'EEGNet+FA', label_runs=True)
    ax.set_ylabel('validation R² (150 held-off trials)')
    ax.fill_between([0, 75], mean - sd, mean + sd, color='#333333', alpha=0.10, lw=0)
    ax.axhline(0.126, color='#2f5d8a', lw=1.2, ls=':')
    ax.annotate('EEGNet, no augmentation: mean 0.126', (12, 0.129), fontsize=7.2, color='#2f5d8a')
    ax.set_ylim(-0.01, 0.15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=6.6,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.28, 1, 0.94))
    fig.savefig(os.path.join(FIGDIR, 'fig_synthetic_frequency_curves.png'), dpi=150)
    plt.close(fig)
    return mean, sd


def seed_spread_figure():
    """Best validation R2 of the five random seeds, one group per training arm."""
    groups = [('EEGNet, stimulation-off', load('eegnet')),
              ('EEGNet + frequency augmentation', load('eegnet_synthetic_frequencies'))]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    offsets = [-0.10, -0.05, 0.0, 0.05, 0.10]
    for position, (label, (_, bests, _)) in enumerate(groups):
        ax.plot(position + np.asarray(offsets), bests, 'o', ms=6.5,
                color='#2f5d8a' if position == 0 else '#d9772a', ls='none',
                label=f'{label}: individual random seeds')
        mean, sd = bests.mean(), bests.std(ddof=1)
        ax.errorbar(position, mean, yerr=sd, fmt='none', ecolor='black',
                    elinewidth=1.4, capsize=6, capthick=1.4, zorder=4)
        ax.hlines(mean, position - 0.18, position + 0.18, color='black', lw=1.8, zorder=4)
        ax.annotate(f'mean {mean:.3f}\nsd {sd:.3f}', (position + 0.22, mean),
                    fontsize=7.6, va='center')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['EEGNet\nstimulation-off',
                        'EEGNet + frequency\naugmentation'], fontsize=8)
    ax.set_xlim(-0.45, 1.55)
    ax.set_ylabel('best validation $R^2$ per random seed')
    ax.set_title('Random-seed spread of best validation $R^2$', fontsize=10)
    ax.legend(fontsize=6.8, frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, 'eegnet_fig_seed_spread.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    m, s = val_curves_figure()
    tm, ts = synthetic_frequency_curves_figure()
    seed_spread_figure()
    print(f'baseline {m:.4f} ± {s:.4f} | frequencies {tm:.4f} ± {ts:.4f}')
