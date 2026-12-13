"""Run the Task 5 transformers on the six sessions that are committed to this repository.

--check    Score the saved checkpoints on the repository's two test-day stimulation sessions (one at 3 Hz, one at
           20 Hz) and compare every R² with the one saved from the full-dataset run. Nothing is tuned or selected,
           so this is not a new read of the test days.
--train N  Train the final transformer for N steps on the one training session in the repository. This shows that
           the training code runs. One session is far too little to reproduce the reported model.

Run from the repository root. Both work on a GPU or a CPU:
    python task5/task5_repo_data.py --check
    python task5/task5_repo_data.py --train 100
"""

import argparse
import os

import pandas as pd
import torch

import task5_config as cfg  # first: it puts the shared Task 3 code on the path
import task5_data as data
from task5_baselines import LabelsOnlyBaseline
from task5_calibrated_test import DRAWS, K_VALUES, MAX_CHECK_DIFFERENCE
from task5_evaluate import evaluate
from task5_improve import BASELINE, INPUTS, load_choice, train_setting
from task5_improve_test import average_rows, score_model
from task5_run_final import SEEDS, run_name
from task5_score import load_model

KEYS = ['model', 'seed', 'session', 'input', 'k', 'draw']
MAX_CPU_DIFFERENCE = 0.01   # the saved scores used 16-bit GPU arithmetic, which a CPU does not repeat exactly
MODEL_ORDER = ['labels-only', 'original', '+ ridge', '+ ridge + jitter', '+ ridge + jitter, 5-seed average']


def score_original(sessions, device):
    """R² of the original transformer and of the labels-only baseline."""
    baseline = LabelsOnlyBaseline()
    tables = []
    for seed in SEEDS:
        model, scale, _ = load_model(run_name('in_context', seed), device)
        table = evaluate(model, sessions, INPUTS, K_VALUES, scale, baseline, draws=DRAWS)
        tables.append(table.assign(model='original', seed=seed))
        print(f'original seed {seed} done', flush=True)
    scores = pd.concat(tables)
    labels = scores[scores.seed == SEEDS[0]].assign(model='labels-only', r2=lambda rows: rows.r2_labels_only)
    return pd.concat([scores, labels])[KEYS + ['r2']]


def score_ridge_models(sessions, device):
    """R² of the two transformers with the ridge step, and of the final model's 5-seed average."""
    ridge_rows, _, _ = score_model('+ ridge', BASELINE, sessions, device, with_controls=False)
    final_rows, predictions, truth = score_model('+ ridge + jitter', load_choice('step2'), sessions, device,
                                                 with_controls=False)
    average = average_rows('+ ridge + jitter, 5-seed average', predictions, truth)
    return pd.DataFrame(ridge_rows + final_rows + average)[KEYS + ['r2']]


def saved_scores():
    """The same rows from the full-dataset run."""
    first = pd.read_csv(os.path.join(cfg.RESULTS_DIR, 'scores_test.csv'), keep_default_na=False)
    first = first[(first.model == 'in_context') & (first.control == 'none')]
    labels = first[first.seed == SEEDS[0]].assign(model='labels-only', r2=lambda rows: rows.r2_labels_only)

    later = pd.read_csv(os.path.join(cfg.RESULTS_DIR, 'improve_test_scores.csv'))
    later = later[later.context == 'own']
    is_average = later.seed == 0
    names = later.model.map({'calibrated': '+ ridge', 'final': '+ ridge + jitter'})
    later = later.assign(model=names.where(~is_average, names + ', 5-seed average'))
    return pd.concat([first.assign(model='original'), labels, later])[KEYS + ['r2']]


def check(device):
    sessions = data.usable_sessions('test', 'stim', allow_missing=True)
    print(f'Scoring {", ".join(sessions)} on the {device.upper()}', flush=True)
    with torch.no_grad():
        scores = pd.concat([score_original(sessions, device), score_ridge_models(sessions, device)])
    table = scores.merge(saved_scores(), on=KEYS, suffixes=('', '_saved'), validate='one_to_one')
    if len(table) != len(scores):
        raise RuntimeError(f'{len(scores) - len(table)} scores have no saved counterpart')

    path = os.path.join(data.new_results_dir(), 'repo_data_check.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path, index=False)

    means = table.groupby(['session', 'input', 'k', 'model']).r2.mean().unstack('model')[MODEL_ORDER]
    print('\nVelocity R², averaged over context draws and seeds. These are two of the 14 test sessions,\n'
          'so the numbers differ from the averages in the paper.\n')
    print(means.round(3).to_string())

    allowed = MAX_CHECK_DIFFERENCE if device == 'cuda' else MAX_CPU_DIFFERENCE
    largest = (table.r2 - table.r2_saved).abs().max()
    passed = largest <= allowed
    print(f'\n{"PASS" if passed else "FAIL"}: {len(table)} scores compared with the saved ones. '
          f'Largest difference {largest:.6f} (allowed {allowed:g}).\nTable: {path}')
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--train', type=int, metavar='N')
    arguments = parser.parse_args()
    device_name = 'cuda' if torch.cuda.is_available() else 'cpu'

    data.build_cache()
    if arguments.check:
        raise SystemExit(0 if check(device_name) else 1)
    train_setting(load_choice('step2'), seed=1, iterations=arguments.train, name='repo_data_demo', device=device_name)
    print(f'Saved in {os.path.join(data.new_runs_dir(), "repo_data_demo")}')
