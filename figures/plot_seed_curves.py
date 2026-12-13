import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / 'task4' / 'training_logs'
FIGURE_DIR = ROOT / 'reports' / 'figures'
SEEDS = [0, 1, 2, 3, 4]
SEED_COLORS = ['#2f6fdb', '#e07b00', '#2e8b57', '#c62828', '#7b4fa8']
RUNNING_MEAN_EPOCHS = 5

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False})


def load_runs(method):
    curves, best_r2, best_points = [], [], []
    for seed in SEEDS:
        run = json.loads((LOG_DIR / f'{method}_seed{seed}.json').read_text())
        log = run['training_log']
        curves.append(([row['epoch'] for row in log], [row['val_r2'] for row in log]))
        best_r2.append(run['best_val_r2'])
        best_points.append((run['best_epoch'], run['best_val_r2']))
    return curves, np.array(best_r2), best_points


def plot_seed_curves(ax, curves, best_points, title, model_name):
    for seed, (epochs, r2) in enumerate(curves):
        ax.plot(epochs, r2, lw=0.85, color=SEED_COLORS[seed], alpha=0.8,
                label=f'{model_name}, random seed {seed}')
    epoch_count = min(len(r2) for _, r2 in curves)
    epochs = np.asarray(curves[0][0][:epoch_count], dtype=float)
    mean = np.asarray([r2[:epoch_count] for _, r2 in curves], dtype=float).mean(axis=0)
    running = np.convolve(mean, np.ones(RUNNING_MEAN_EPOCHS) / RUNNING_MEAN_EPOCHS, mode='valid')
    ax.plot(epochs, mean, lw=2.6, color='black', label=f'{model_name} random-seed mean (n=5)')
    ax.plot(epochs[RUNNING_MEAN_EPOCHS - 1:], running, lw=1.4, color='#333333', ls='--',
            label=f'{model_name} 5-epoch running mean')
    ax.plot([epoch for epoch, _ in best_points], [r2 for _, r2 in best_points], 'o', ms=4.5,
            color='#c62828', ls='none', label=f'{model_name} kept checkpoint')
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel('training epoch')
    ax.set_xlim(0)


def plot_validation_curves():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), sharey=True)

    curves, best_r2, best_points = load_runs('eegnet')
    mean, sd = best_r2.mean(), best_r2.std(ddof=1)
    plot_seed_curves(axes[0], curves, best_points, '(a) EEGNet, stimulation-off', 'EEGNet')
    axes[0].set_ylabel('validation R² (150 held-off clean trials)')

    augmented_curves, _, augmented_best_points = load_runs('eegnet_synthetic_frequencies')
    plot_seed_curves(axes[1], augmented_curves, augmented_best_points,
                     '(b) EEGNet+FA, stimulation-on target', 'EEGNet+FA')
    axes[1].axhline(mean, color='#2f5d8a', lw=1.1, ls=':',
                    label=f'EEGNet stimulation-off mean ({mean:.3f})')

    for ax in axes:
        ax.set_xlim(0, 105)
        ax.set_ylim(-0.01, 0.16)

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
    fig.savefig(FIGURE_DIR / 'fig_val_curves.png', dpi=150)
    plt.close(fig)
    return mean, sd


def plot_augmented_curves():
    curves, best_r2, best_points = load_runs('eegnet_synthetic_frequencies')
    mean, sd = best_r2.mean(), best_r2.std(ddof=1)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    plot_seed_curves(ax, curves, best_points,
                     'EEGNet + frequency augmentation: one colour per run', 'EEGNet+FA')
    ax.set_ylabel('validation R² (150 held-off trials)')
    ax.fill_between([0, 75], mean - sd, mean + sd, color='#333333', alpha=0.10, lw=0)
    ax.axhline(0.126, color='#2f5d8a', lw=1.2, ls=':')
    ax.annotate('EEGNet, no augmentation: mean 0.126', (12, 0.129), fontsize=7.2, color='#2f5d8a')
    ax.set_ylim(-0.01, 0.15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=6.6,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.28, 1, 0.94))
    fig.savefig(FIGURE_DIR / 'fig_synthetic_frequency_curves.png', dpi=150)
    plt.close(fig)
    return mean, sd


def plot_seed_spread():
    groups = [('EEGNet, stimulation-off', load_runs('eegnet')[1]),
              ('EEGNet + frequency augmentation', load_runs('eegnet_synthetic_frequencies')[1])]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    offsets = [-0.10, -0.05, 0.0, 0.05, 0.10]
    for position, (label, best_r2) in enumerate(groups):
        ax.plot(position + np.asarray(offsets), best_r2, 'o', ms=6.5,
                color='#2f5d8a' if position == 0 else '#d9772a', ls='none',
                label=f'{label}: individual random seeds')
        mean, sd = best_r2.mean(), best_r2.std(ddof=1)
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
    fig.savefig(FIGURE_DIR / 'eegnet_fig_seed_spread.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    baseline_mean, baseline_sd = plot_validation_curves()
    augmented_mean, augmented_sd = plot_augmented_curves()
    plot_seed_spread()
    print(f'baseline {baseline_mean:.4f} ± {baseline_sd:.4f} | '
          f'frequencies {augmented_mean:.4f} ± {augmented_sd:.4f}')
