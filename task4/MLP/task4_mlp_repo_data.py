"""Replay the Task 4 MLP and check its archived sample scores."""
import argparse
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'task3'))

from task3_decoder_check import add_arguments, run_check
from task3_paths import MLP_ARCHIVED_WEIGHTS, MLP_RESULTS, mlp_checkpoint
from task4_mlp_evaluate import ROOT, RUNS, evaluate, parrm_high_path
from task4_mlp_evaluate_off import CALIBRATION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument('--checkpoint', type=Path, help='Trusted original OFF checkpoint')
    checkpoints.add_argument('--checkpoint-dir', type=Path,
                             help='Check all three models using off/, on_1x/ and on_10x/ checkpoints')
    checkpoints.add_argument('--all-models', action='store_true',
                             help='Check the three original checkpoints bundled in the checkout')
    args = parser.parse_args()
    torch.set_num_threads(4)
    folder = 'validation' if args.split == 'val' else 'test'
    checkpoint_dir = args.checkpoint_dir
    if args.all_models or checkpoint_dir is not None:
        checkpoint_dir = checkpoint_dir or MLP_ARCHIVED_WEIGHTS
        runs = RUNS
        checkpoint = None
        calibration = None
        bundled = MLP_RESULTS / 'sample_reference' / folder / 'sessions.csv'
        external = args.checkpoint_dir / folder / 'sessions.csv' if args.checkpoint_dir else None
        archive = args.archive or (external if external is not None and external.is_file() else bundled)
    else:
        runs = ('off',)
        bundled = MLP_ARCHIVED_WEIGHTS / 'off' / 'checkpoint.pt'
        checkpoint = args.checkpoint or (bundled if bundled.is_file() else mlp_checkpoint('off'))
        calibration = CALIBRATION
        archive = args.archive or MLP_RESULTS / 'off_only' / folder / 'sessions.csv'
    def replay(output, sources):
        return evaluate(args.split, 'cpu', runs=runs, checkpoint=checkpoint, calibration=calibration,
                        checkpoint_dir=checkpoint_dir, output_root=output, sample=True,
                        compare_gru=False, selected_sources=sources, compare_saved=False)

    return run_check(args, 'mlp', ROOT, runs, parrm_high_path, archive, replay)


if __name__ == '__main__':
    raise SystemExit(main())
