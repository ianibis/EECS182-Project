#!/usr/bin/env python3
"""Run GRU and MLP checks, short OFF training and plots from a checkout."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checks-only', action='store_true', help='Replay the archived checkpoints only')
    parser.add_argument('--output', type=Path, help='Fresh output directory outside the checkout')
    parser.add_argument('--epochs', type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    output = args.output.resolve() if args.output else Path(mkdtemp(prefix='eecs182-gru-mlp-')).resolve()
    if output.is_relative_to(ROOT):
        parser.error('--output must be outside the checkout')
    if args.output:
        try:
            output.mkdir(parents=True)
        except OSError as error:
            parser.error(f'Could not create a fresh output directory: {error}')

    env = dict(os.environ, TASK3_DATA_ROOT=str(ROOT / 'data'),
               MPLCONFIGDIR=str(output / '.matplotlib'))
    print(f'Repository inputs: {env["TASK3_DATA_ROOT"]}\nResults: {output}', flush=True)
    outcomes = {}

    def run(label, script, *arguments):
        print(f'\n{label}', flush=True)
        command = [sys.executable, '-B', script, *map(str, arguments)]
        outcomes[label] = subprocess.run(command, cwd=ROOT, env=env).returncode == 0
        return outcomes[label]

    if not args.checks_only:
        training = ('--sample', '--epochs', args.epochs, '--device', 'cpu', '--output')
        gru_trained = run('GRU OFF training', 'task3/task3_gru_multitask_v1.py',
                          *training, output / 'gru-train')
        mlp_trained = run('MLP OFF training', 'task4/MLP/task4_mlp_train.py',
                          *training, output / 'mlp-train')
        if gru_trained and mlp_trained:
            inputs = ('--gru-output', output / 'gru-train', '--mlp-output', output / 'mlp-train')
            run('Training curves', 'figures/sample/plot_training_curves_sample.py',
                *inputs, '--output-dir', output / 'training-curves')
            run('Validation curves', 'figures/sample/plot_validation_curves_sample.py',
                *inputs, '--output-dir', output / 'validation-curves')

    for split in ('test', 'val'):
        gru = output / f'gru-{split}'
        mlp = output / f'mlp-{split}'
        gru_checked = run(f'GRU {split} check', 'task3/task3_gru_repo_data.py',
                          '--check', '--split', split, '--output', gru)
        mlp_checked = run(f'MLP {split} check', 'task4/MLP/task4_mlp_repo_data.py',
                          '--check', '--all-models', '--split', split, '--output', mlp)
        if not args.checks_only and gru_checked and mlp_checked:
            run(f'{split} comparison', 'figures/sample/plot_figure3_sample.py',
                '--split', split, '--gru-output', gru / 'evaluation', '--mlp-output',
                mlp / 'evaluation', '--output-dir', output / f'comparison-{split}')

    for label, passed in outcomes.items():
        print(f'{"PASS" if passed else "FAIL"} {label}')
    print(f'Reports: {output}')
    return 0 if all(outcomes.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
