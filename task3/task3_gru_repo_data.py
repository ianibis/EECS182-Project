"""Replay the Task 3 GRU ensemble and check its archived sample scores."""
import argparse
from pathlib import Path

import torch

import task3_gru_evaluate as gru_eval
from task3_decoder_check import add_arguments, run_check
from task3_paths import GRU_ARCHIVED_WEIGHTS, GRU_RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    bundled = GRU_ARCHIVED_WEIGHTS / gru_eval.CHECKPOINT.name
    parser.add_argument('--checkpoint', type=Path,
                        default=bundled if bundled.is_file() else gru_eval.CHECKPOINT,
                        help='Trusted original seed-1 checkpoint, with its archived peers available')
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = 'validation' if args.split == 'val' else 'test'
    archive = args.archive or GRU_RESULTS / folder / 'sessions.csv'
    def score(output, sources):
        data = gru_eval.evaluate(args.split, 'cpu', sample=True, output_dir=output,
                                 checkpoint=args.checkpoint, selected_sources=sources, compare_saved=False)
        return data.assign(run='ensemble')

    return run_check(args, 'gru', gru_eval.ROOT, ('ensemble',), gru_eval.parrm_high_path,
                     archive, score)


if __name__ == '__main__':
    raise SystemExit(main())
