import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import EECS182_NHP_data_loader as loader

OUT = ROOT / 'figures' / 'output' / 'causal_convolution.png'
SESSION = 'Butters-250520-095355'
KERNEL = 500      # samples at 1 kHz
TRIAL_SAMPLES = 2000
PAD = KERNEL - 1  # left-only padding


def load_trial():
    data = ROOT / 'data'
    paths = loader.Paths(
        root=str(data),
        export_dir=str(data / 'export_outputs' / 'h5_export_outputs'),
        trial_dir=str(data / 'export_outputs' / 'trials'),
        kin_dir=str(data / 'kinematics_v3' / 'bins50ms'),
    )
    manifest = loader.load_manifest(paths, str(ROOT / 'EECS182_data_manifest.csv'))
    session = loader.load_session(SESSION, paths, channels='fixed', manifest=manifest)
    loader.normalize(session)
    trial = session.included.iloc[0]
    start = np.searchsorted(session.t, trial.t_go - 0.5)
    signal = session.lfp[0, start:start + TRIAL_SAMPLES].astype(float)
    return np.convolve(signal, np.ones(10) / 10, mode='same')


def draw_kernel_window(ax, t, y, color, label):
    ax.add_patch(Rectangle((t - PAD, y - 0.12), KERNEL, 0.24, facecolor=color,
                           edgecolor=color, alpha=0.22, lw=0.8))
    ax.plot([t - PAD, t], [y, y], color=color, lw=1.8)
    ax.plot([t - PAD, t - PAD], [y - 0.18, y + 0.18], color=color, lw=1.0)
    ax.plot([t, t], [y - 0.18, y + 0.18], color=color, lw=1.0)
    ax.text(t - PAD + 6, y + 0.25, label, ha='left', va='bottom',
            fontsize=7.8, color=color, fontweight='bold')


def plot_causal_convolution():
    signal = load_trial()
    padded = np.concatenate([np.zeros(PAD), signal])
    sample = np.arange(-PAD, TRIAL_SAMPLES)
    y_low = min(-2.5, np.nanpercentile(padded, 0.5))
    y_high = max(2.5, np.nanpercentile(padded, 99.5))

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10.0, 5.6), gridspec_kw={'height_ratios': [1.0, 1.2]})

    top.axvspan(-PAD, 0, color='#d9dde2', alpha=0.8, lw=0)
    top.plot(sample, padded, color='#1f2328', lw=0.85)
    top.axvline(0, color='#6e7781', lw=0.9, ls='--')
    top.set_xlim(-PAD - 10, TRIAL_SAMPLES + 10)
    top.set_ylim(y_low - 3.4, y_high + 0.5)
    top.set_ylabel('LFP (z)')
    top.set_xlabel('sample (1 kHz; 0 = first LFP sample)')
    top.set_title('(a) one 2 s trial, left-padded before the first sample', loc='left')
    top.annotate('', xy=(-PAD, y_high - 0.2), xytext=(0, y_high - 0.2),
                 arrowprops=dict(arrowstyle='<->', color='#57606a', lw=1.0))
    top.text(-PAD / 2, y_high - 0.05, f'{PAD} zero samples', ha='center',
             fontsize=7.5, color='#57606a')
    top.text(6, y_high - 0.05, 'signal starts', ha='left', fontsize=7.5,
             color='#57606a')
    draw_kernel_window(top, 0, y_low - 1.2, '#c62828', 'y[0]')
    draw_kernel_window(top, TRIAL_SAMPLES - 1, y_low - 2.2, '#2f6fdb', f'y[{TRIAL_SAMPLES - 1}]')

    left, right = -PAD - 20, 760
    keep = (sample >= left) & (sample <= right)
    bottom.axvspan(-PAD, 0, color='#d9dde2', alpha=0.8, lw=0)
    bottom.plot(sample[keep], padded[keep], color='#1f2328', lw=0.9)
    bottom.axvline(0, color='#6e7781', lw=0.9, ls='--')
    bottom.set_xlim(left, right)
    bottom.set_ylim(y_low - 5.2, y_high + 0.5)
    bottom.set_xlabel('sample')
    bottom.set_ylabel('padded input')
    bottom.set_title('(b) zoom on the left edge: the first three kernel positions',
                     loc='left')
    bottom.text(-PAD / 2, y_high - 0.05, f'{PAD} zeros', ha='center',
                fontsize=7.5, color='#57606a')
    bottom.text(6, y_high - 0.05, 'x[0]', ha='left', fontsize=7.5,
                color='#57606a')
    draw_kernel_window(bottom, 0, y_low - 1.5, '#c62828', 'y[0]')
    draw_kernel_window(bottom, 250, y_low - 3.0, '#e07b00', 'y[250]')
    draw_kernel_window(bottom, 499, y_low - 4.5, '#2f8f4e', 'y[499]')
    bottom.text(520, y_low - 1.0,
                'y[0]:   499 zeros + x[0]\n'
                'y[250]: 249 zeros + x[0..250]\n'
                'y[499]:   0 zeros + x[0..499]',
                ha='left', va='top', fontsize=7.2, color='#1f2328',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                          edgecolor='#d0d7de', alpha=0.95))

    fig.suptitle(
        f'Causal temporal convolution: K1={KERNEL} samples, left-only padding '
        f'K1-1={PAD};  y[t] = sum_k w[k] x_pad[t+k]',
        fontsize=10)
    fig.text(0.5, 0.005,
             'x_pad[s] = 0 for s < 0. Each kernel window ends at its output index t, '
             'so no output sees a future sample.', ha='center', fontsize=8,
             color='#57606a')
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print('wrote', OUT)


if __name__ == '__main__':
    plot_causal_convolution()
