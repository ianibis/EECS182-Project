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

FIGURES = ROOT / 'reports' / 'figures'
SCORES_CSV = ROOT / 'task4_results' / 'task4_2_eegnet_off.csv'
SPLITS = json.loads((ROOT / 'splits.json').read_text())

SEEDS = [0, 1, 2, 3, 4]
COLORS = {'single seed': '#2f6fdb', '5-seed ensemble': '#e07b00',
          'EEGNet + synth. freq.': '#2e8b57'}
SEED_COLORS = ['#2f6fdb', '#e07b00', '#2e8b57', '#c62828', '#7b4fa8']
R2_LABEL = '$R^2$ (average of the $v_x$ and $v_y$ scores)'

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False})


def load_scores():
    scores = pd.read_csv(SCORES_CSV)
    scores['day'] = scores.session.str.split('-').str[1]
    return scores


def average_per_day(scores):
    return {label: scores[scores.method == method].groupby('day')[['r2_ave', 'r2_off_ave']].mean()
            for label, method in (('single seed', 'eegnet'),
                                  ('5-seed ensemble', 'eegnet_ensemble'),
                                  ('EEGNet + synth. freq.', 'eegnet_synthetic_frequencies'))}


def plot_per_day_r2():
    scores = load_scores()
    days = sorted(scores.day.unique())
    per_day = average_per_day(scores)
    width = 0.26
    x = np.arange(len(days))

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, column, title in zip(axes, ('r2_off_ave', 'r2_ave'),
                                 ('(a) clean input (stimulation off)',
                                  '(b) stimulated input (stimulation on)')):
        for index, (label, table) in enumerate(per_day.items()):
            ax.bar(x + (index - 1) * width, table.loc[days, column].to_numpy(), width,
                   label=label, color=COLORS[label], edgecolor='white', linewidth=0.4)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(days)
        ax.set_xlabel('held-out test day')
        ax.set_title(title)
    axes[0].set_ylabel(R2_LABEL)
    axes[0].annotate('0 = the constant-mean predictor', (0.02, 0.03),
                     xycoords='axes fraction', fontsize=7.2, color='#57606a')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=7.8,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / 'fig_perday_r2.png', dpi=200)
    plt.close(fig)


def plot_ensemble():
    scores = load_scores()
    days = sorted(scores.day.unique())
    ensemble_r2 = scores[scores.method == 'eegnet_ensemble'].groupby('day').r2_off_ave.mean().loc[days]
    seed_r2 = (scores[scores.method == 'eegnet'].groupby(['day', 'seed']).r2_off_ave.mean()
               .unstack().loc[days])

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    x = np.arange(len(days))
    markers = ['o', 's', '^', 'v', 'D']
    for index, seed in enumerate(SEEDS):
        ax.scatter(x, seed_r2[seed].to_numpy(), s=30, marker=markers[index],
                   color=SEED_COLORS[index], edgecolor='white', linewidth=0.4,
                   label=f'run with seed {seed}', zorder=3)
    ax.plot(x, seed_r2.mean(axis=1), color='#333333', lw=1.4, zorder=2,
            label='mean of the five runs (trend line)')
    ax.plot(x, ensemble_r2, color='black', lw=1.0, ls='--', marker='D', ms=6, zorder=4,
            label='5-seed ensemble (mean of the predictions)')
    ax.axhline(0, color='black', lw=0.8, label='0 = the constant-mean predictor')

    ax.set_xticks(x)
    ax.set_xticklabels(days)
    ax.set_xlim(-0.5, len(days) - 0.5)
    ax.set_xlabel('held-out test day')
    ax.set_ylabel(R2_LABEL)
    ax.set_title('Clean input only (stimulation off)')
    handles, labels = ax.get_legend_handles_labels()
    legend_order = [2, 1, 0, 3, 4, 5, 6, 7]
    fig.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order],
               loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    fig.savefig(FIGURES / 'fig_ensemble.png', dpi=200)
    plt.close(fig)


def predict_best_day_session():
    scores = load_scores()
    best_day = scores[scores.method == 'eegnet'].groupby('day').r2_off_ave.mean().idxmax()
    session = sorted(s for s in utils.sessions_in_split('test', utils.STIMULATION_ON)
                     if s.split('-')[1] == best_day)[0]
    _, clean_dataset = utils.stimulation_on_test_pairs()[session]

    model = utils.CausalEEGNet(temporal_filters_n=8, depth_multiplier=2, kernel_samples=500,
                               separable_samples=62, dropout=0.25)
    state = torch.load(Path(utils.CHECKPOINT_DIR) / 'task4_2_eegnet_seed0.pt',
                       map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    prediction = utils.predict(model.eval(), clean_dataset['features'])
    valid = clean_dataset['valid_bins']
    return session, clean_dataset['targets'][valid], prediction[valid]


def plot_r2_vs_rmse():
    session, measured, predicted = predict_best_day_session()
    session_r2 = float(np.nanmean(utils.r2_per_target(measured, predicted)))
    seconds = np.arange(len(measured)) * utils.BIN_S

    fig, (trace_ax, scatter_ax, rmse_ax) = plt.subplots(
        1, 3, figsize=(9.8, 3.5), gridspec_kw={'width_ratios': [1.3, 1, 1.15]})

    window = seconds <= 10.0
    trace_ax.plot(seconds[window], measured[window, 0], color='#1f2328', lw=1.3,
                  label='measured $v_x$')
    trace_ax.plot(seconds[window], predicted[window, 0], color='#2f6fdb', lw=1.3,
                  label='predicted $v_x$')
    trace_ax.set_xlabel('time within one session (s)')
    trace_ax.set_ylabel('$v_x$ (cm/s)')
    trace_ax.set_title('(a) first 10 s of one held-out session', fontsize=9.5)
    trace_ax.legend(fontsize=7.2, frameon=False, ncol=2, loc='upper center',
                    bbox_to_anchor=(0.5, -0.22))

    per_axis_r2 = utils.r2_per_target(measured, predicted)
    for column, (label, color) in enumerate((('$v_x$', '#2f6fdb'), ('$v_y$', '#d9772a'))):
        scatter_ax.scatter(measured[:, column], predicted[:, column], s=9, alpha=0.5,
                           color=color, lw=0,
                           label=f'{label}: $R^2$ {per_axis_r2[column]:+.2f}')
    span = float(np.nanpercentile(np.abs(measured), 99.5)) * 1.15
    scatter_ax.plot([-span, span], [-span, span], color='#9aa0a6', lw=1.0, ls='--',
                    label='predicted = measured')
    scatter_ax.axhline(0, color='#c8ccd0', lw=0.8)
    scatter_ax.axvline(0, color='#c8ccd0', lw=0.8)
    scatter_ax.set_xlim(-span, span)
    scatter_ax.set_ylim(-span, span)
    scatter_ax.set_xlabel('measured velocity (cm/s)')
    scatter_ax.set_ylabel('predicted velocity (cm/s)')
    scatter_ax.set_title(f'(b) every scored bin, mean $R^2$ {session_r2:+.2f}', fontsize=9.5)
    scatter_ax.legend(fontsize=7.0, frameon=False, loc='upper left')

    days = sorted(load_scores().day.unique())
    # copied by hand from the per-day RMSE table in the report
    rmse = {'mean predictor': [65.0, 61.0, 68.0, 63.0, 65.0],
            '5-seed ensemble': [65.6, 58.0, 63.2, 61.6, 64.5],
            'EEGNet + synth. freq.': [63.4, 58.8, 65.5, 62.0, 64.9]}
    rmse_colors = {'mean predictor': '#7a828a', '5-seed ensemble': '#2f6fdb',
                   'EEGNet + synth. freq.': '#2e8b57'}
    x = np.arange(len(days))
    width = 0.26
    for index, (label, values) in enumerate(rmse.items()):
        rmse_ax.bar(x + (index - 1) * width, values, width, label=label,
                    color=rmse_colors[label], edgecolor='white', linewidth=0.4)
    rmse_ax.set_xticks(x)
    rmse_ax.set_xticklabels(days, rotation=30, fontsize=7.5)
    rmse_ax.set_xlabel('held-out test day')
    rmse_ax.set_ylabel('velocity RMSE (cm/s)')
    rmse_ax.set_ylim(50, 76)
    rmse_ax.set_title('(c) velocity error per day', fontsize=9.5)
    rmse_ax.legend(fontsize=6.8, frameon=False, loc='upper left', ncol=1)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / 'fig_r2_vs_rmse.png', dpi=200)
    plt.close(fig)
    return session, session_r2


def highpass(signal, sample_rate, cutoff_hz):
    width = int(round(sample_rate / cutoff_hz)) | 1
    kernel = np.ones(width) / width
    pad = width // 2
    return signal - np.convolve(np.pad(signal, (pad, pad), mode='reflect'), kernel,
                                mode='valid')


def fold_cycle(times, values, period):
    # median and IQR, not mean and std: a few transients of thousands of z would swamp a mean
    bins = int(round(period * 1000))
    phase_bin = np.clip((np.mod(times, period) / period * bins).astype(int), 0, bins - 1)
    order = np.argsort(phase_bin, kind='stable')
    phase_bin, values = phase_bin[order], values[order]
    edges = np.searchsorted(phase_bin, np.arange(bins + 1))
    median = np.full(bins, np.nan)
    low = np.full(bins, np.nan)
    high = np.full(bins, np.nan)
    for b in range(bins):
        block = values[edges[b]:edges[b + 1]]
        if block.size:
            median[b] = np.median(block)
            low[b], high[b] = np.percentile(block, [25, 75])
    phase_ms = (np.arange(bins) + 0.5) / bins * period * 1000
    return phase_ms, median, low, high


def plot_artifact(stimulated_session, frequency, filename, highpass_hz=None):
    stimulated = utils.lab_loader.load_session(stimulated_session, utils.LOADER_PATHS,
                                               with_lfp=True, manifest=utils.MANIFEST_TABLE)
    utils.lab_loader.normalize(stimulated)
    reference = utils.lab_loader.load_session(SPLITS['off_reference'][stimulated_session],
                                              utils.LOADER_PATHS, with_lfp=True,
                                              manifest=utils.MANIFEST_TABLE)
    utils.lab_loader.normalize(reference)

    channel = int(np.argmax(np.nanmax(np.abs(stimulated.lfp), axis=1)))
    signal, clean = stimulated.lfp[channel], reference.lfp[channel]
    sample_rate = 1 / np.median(np.diff(stimulated.t))
    stimulation_on = stimulated.stim_on.astype(bool)
    measured_hz = float(stimulated.attrs.get('am_freq_measured_hz', frequency) or frequency)
    period_s = 1.0 / measured_hz

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.8))

    start = stimulated.t[int(np.argmax(np.abs(signal)))] - 0.5
    on_window = (stimulated.t >= start) & (stimulated.t <= start + 1.0)
    off_window = (reference.t >= start) & (reference.t <= start + 1.0)
    top.plot(reference.t[off_window] - start, clean[off_window][:on_window.sum()],
             color='#6b7280', lw=0.9, ls='--', label='unstimulated (same day)')
    top.plot(stimulated.t[on_window] - start, signal[on_window], color='#c62828', lw=1.0,
             label='stimulated')
    low, high = np.nanmin(signal[on_window]), np.nanmax(signal[on_window])
    margin = 0.12 * (high - low)
    top.set_ylim(low - margin, high + margin)
    top.set_xlim(0, 1)
    top.set_xlabel('time (s)')
    top.set_ylabel('LFP (z)')
    top.set_title(f'(a) raw LFP, channel {channel}, one second', loc='left')
    top.legend(fontsize=7, frameon=False, loc='upper right')

    trace = signal if highpass_hz is None else highpass(signal, sample_rate, highpass_hz)
    phase_ms, median, low, high = fold_cycle(stimulated.t[stimulation_on], trace[stimulation_on], period_s)
    clean_trace = clean if highpass_hz is None else highpass(clean, sample_rate, highpass_hz)
    clean_phase_ms, clean_median, _, _ = fold_cycle(reference.t, clean_trace, period_s)

    bottom.fill_between(phase_ms, low, high, color='#c62828', alpha=0.18, lw=0)
    bottom.plot(phase_ms, median, color='#c62828', lw=1.3, label='stimulated')
    bottom.plot(clean_phase_ms, clean_median, color='#6b7280', lw=0.9, ls='--',
                label='unstimulated (same day)')
    bottom.axhline(0, color='#c8ccd0', lw=0.8)
    bottom.set_xlim(0, 1000 / measured_hz)
    low_y = float(np.nanmin(low))
    high_y = float(np.nanmax(high))
    margin = 0.05 * (high_y - low_y)
    bottom.set_ylim(low_y - margin, high_y + margin)
    bottom.set_xlabel('phase within one stimulation period (ms)')
    bottom.set_ylabel('LFP (z)' + (f', above {highpass_hz:g} Hz' if highpass_hz else ''))
    bottom.set_title(f'(b) median over {1000 / measured_hz:.0f} ms cycles, '
                     f'band is the 25-75% range', loc='left')
    bottom.legend(fontsize=7, frameon=False, loc='upper right')

    fig.suptitle(f'{frequency:g} Hz AM · {stimulated_session} · channel {channel}', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200)
    plt.close(fig)
    return channel, float(np.nanmax(median) - np.nanmin(median))


if __name__ == '__main__':
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_per_day_r2()
    plot_ensemble()
    print('wrote per-day and ensemble figures')
    session, r2 = plot_r2_vs_rmse()
    print(f'wrote r2-vs-rmse figure from {session}, clean R2 {r2:+.3f}')
    channel, spread = plot_artifact('Butters-250613-110147', 3.0, 'fig_artifact_3hz.png')
    print(f'3 Hz  channel {channel}, folded spread {spread:.2f} z')
    channel, spread = plot_artifact('Butters-250616-102853', 20.0, 'fig_artifact_20hz.png',
                                    highpass_hz=5)
    print(f'20 Hz channel {channel}, folded spread {spread:.2f} z')
