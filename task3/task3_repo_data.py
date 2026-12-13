"""Check the saved ridge decoder on the sessions that are committed to this repository.

--check         Score the saved Task 3.1 ridge decoder on the test sessions with stimulation that are present,
                and repeat the Task 3.2 refit on k labeled trials. Compare every R² with the one saved from the
                full-dataset run. This repository has two such sessions, one at 3 Hz and one at 20 Hz. Nothing is
                tuned or selected, so this is not a new read of the test days.
--save-decoder  Fit the decoder on the full dataset and save its weights. The repository has 1 of the 13
                training sessions, so this needs the full dataset. The saved file is committed.

Run from the repository root. Ridge has a closed form, so a CPU is enough (a few seconds):
    python task3/task3_repo_data.py --check

What is scored on each session (query trials, blocks 3-5):

    the decoder as trained       same-day session without stimulation, recorded, PARRM-cleaned and 10x artifact
    refit on k labeled trials    k = 2, 5, 10, 20, every calibration draw in splits.json, PARRM-cleaned

The penalties (λ of the decoder, mu of each refit) are the ones saved from the full run. They were chosen on
validation sessions that are not in this repository, so that choice cannot be repeated here.
"""

import argparse
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Where the recordings are, in the order Task 5 uses (task5/task5_config.py): TASK3_DATA_ROOT if you set it,
# then data/exports/ (a local copy of the full dataset), then the six sessions committed under data/.
if not os.environ.get('TASK3_DATA_ROOT') and not os.path.isdir(os.path.join(REPO, 'data', 'exports')):
    os.environ['TASK3_DATA_ROOT'] = os.path.join(REPO, 'data')

import task3_common as C  # noqa: E402  (reads TASK3_DATA_ROOT when imported)
import task3_2_parrm as P  # noqa: E402

DECODER_FILE = os.path.join(C.RESULTS_DIR, f'task3_1_ridge_decoder_{C.run_tag(C.N_LAGS)}.npz')
PARTIAL_DIR = os.path.join(REPO, 'data', 'task3_partial')  # new files made without all 70 sessions (git-ignored)
AMP10_VARIANTS = ('parrm_amp10', 'task3_parrm_amp_s0010p000')  # the 10x features: local name, committed name
MAX_DIFFERENCE = 1e-4  # the scores have a closed form, so only rounding differs between computers


def has_features(session, variant):
    return os.path.isfile(os.path.join(C.F.features_dir(C.PATHS, variant), f'{session}.h5'))


def is_present(session, variants, strict=True):
    """True if a session's trial table, kinematics and features are all here.

    This repository holds six of the 70 sessions, so the check scores the ones it finds. With `strict`,
    a session that has only some of its files is an error, not a skip.
    """
    files = [os.path.join(C.PATHS.trial_dir, f'{session}_trials.csv'),
             os.path.join(C.PATHS.kin_dir, f'{session}_bins50ms.csv')]
    files += [os.path.join(C.F.features_dir(C.PATHS, variant), f'{session}.h5') for variant in variants]
    missing = [path for path in files if not os.path.isfile(path)]
    if strict and missing and len(missing) < len(files):
        raise FileNotFoundError(f'{session} is incomplete: missing {missing}')
    return not missing


def training_sessions():
    """The stimulation-OFF sessions the decoder is trained on (task3_common.fit_off_decoder)."""
    return [session for session in C.sessions('train', 'no_stim') if C.has_cm_velocity(session)]


def save_decoder():
    needed = training_sessions() + C.sessions('val', 'no_stim')
    missing = [session for session in needed if not is_present(session, C.REFERENCES, strict=False)]
    if missing:
        raise SystemExit(f'The decoder is fit on the full dataset: {len(missing)} of its {len(needed)} training and '
                         f'validation sessions are not in {C.DATA}.')
    decoder = C.fit_off_decoder(C.N_LAGS)
    C.print_lambda_search(decoder['search'])
    model = decoder['model']
    np.savez(DECODER_FILE, W=model.W, b=model.b, lam=model.lam, reference=decoder['reference'], n_lags=C.N_LAGS,
             feature_set=C.FEATURE_SET, training_sessions=training_sessions())
    print(f'Saved {os.path.relpath(DECODER_FILE, REPO)}')


def load_decoder():
    """The saved decoder, the feature variant it reads and its number of lags."""
    with np.load(DECODER_FILE) as saved:
        model = C.RidgeModel(W=saved['W'], b=saved['b'], lam=float(saved['lam']))
        return model, str(saved['reference']), int(saved['n_lags'])


def score_session(model, session, raw, clean, n_lags, saved):
    """Every score of one session beside its saved value."""
    k0, amp10, draws = saved
    off = C.splits()['off_reference'][session]
    amp10_variant = next((variant for variant in AMP10_VARIANTS if has_features(session, variant)), None)
    bins_on = k0.loc[session, 'n_bins_on']
    inputs = [('no stimulation', off, raw, k0.loc[session, 'r2_off'], k0.loc[session, 'n_bins_off']),
              ('recorded', session, raw, k0.loc[session, 'r2_on_raw'], bins_on),
              ('PARRM-cleaned', session, clean, k0.loc[session, 'r2_on_parrm'], bins_on)]
    if amp10_variant:
        inputs.append(('10x artifact', session, amp10_variant, amp10.loc[session, 'r2_on_amp10'],
                       amp10.loc[session, 'n_bins_on']))
    else:
        print(f'{session}: no 10x features in {C.F.features_dir(C.PATHS, AMP10_VARIANTS[0])}, so that score is skipped')

    rows = []
    for name, scored, variant, r2_saved, bins_saved in inputs:
        score = C.score_session(model, scored, variant, n_lags)
        rows.append(dict(session=session, input=name, k=0, draw=0, r2=score['r2'], r2_saved=r2_saved,
                         n_bins=score['n_bins'], n_bins_saved=bins_saved))

    data = P.RefitSession(session, clean, n_lags)  # the Task 3.2 refit, with the saved mu of each k
    for row in draws[(draws.session == session) & (draws.k > 0)].itertuples():
        adapter, _ = data.adapter(P.k_draws(session, row.k)[row.draw])
        score = data.score(adapter.fit(model, row.mu))
        rows.append(dict(session=session, input='PARRM-cleaned, refit', k=row.k, draw=row.draw, r2=score['r2'],
                         r2_saved=row.r2, n_bins=score['n_bins'], n_bins_saved=bins_on))
    return rows


def check():
    if not os.path.isfile(DECODER_FILE):
        raise SystemExit(f'{DECODER_FILE} is missing. It is made with --save-decoder on the full dataset.')
    model, raw, n_lags = load_decoder()
    clean = C.PARRM_VARIANT[raw]
    sessions = [session for session in C.sessions('test', 'stim') if is_present(session, (raw, clean))]
    if not sessions:
        raise SystemExit(f'No test session with stimulation in {C.DATA}')
    absent = sorted({C.splits()['off_reference'][session] for session in sessions
                     if not is_present(C.splits()['off_reference'][session], (raw,))})
    if absent:
        raise SystemExit(f'The same-day sessions without stimulation are missing: {absent}')
    print(f'Features: {os.path.join(C.DATA, "features")}\nScoring {", ".join(sessions)}', flush=True)

    def read(name):
        return pd.read_csv(os.path.join(C.RESULTS_DIR, f'{name}_{C.run_tag(n_lags)}.csv'))

    saved = (read('task3_2_test_results').set_index('session'),
             read('task3_1_semisynthetic_test_results').set_index('session'),
             read('task3_2_traditional_test_draws'))
    table = pd.DataFrame([row for session in sessions
                          for row in score_session(model, session, raw, clean, n_lags, saved)])
    table['difference'] = (table.r2 - table.r2_saved).abs()

    path = os.path.join(PARTIAL_DIR, 'repo_data_check.csv')
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    table.to_csv(path, index=False)

    names = table.input.where(table.k == 0, 'refit, k = ' + table.k.astype(str))
    means = table.assign(score=names).groupby(['session', 'score'], sort=False).r2.mean().unstack('score')
    print('\nVelocity R² on the query trials; the refits are averaged over their calibration draws.')
    total = len(C.sessions('test', 'stim'))
    if len(sessions) < total:
        print(f'These are {len(sessions)} of the {total} test sessions, so the numbers differ from the averages '
              f'in the paper.')
    print('\n' + means.round(3).to_string())

    wrong_bins = table[table.n_bins != table.n_bins_saved]
    largest = table.difference.max()
    passed = wrong_bins.empty and largest <= MAX_DIFFERENCE
    if not wrong_bins.empty:
        print(f'\n{len(wrong_bins)} scores use a different number of bins than the saved ones, so the features '
              f'differ from the ones the saved scores were made on.')
    print(f'\n{"PASS" if passed else "FAIL"}: {len(table)} scores compared with the saved ones. '
          f'Largest difference {largest:.2g} (allowed {MAX_DIFFERENCE:g}).\nTable: {path}')
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--save-decoder', action='store_true')
    arguments = parser.parse_args()
    if arguments.save_decoder:
        save_decoder()
    else:
        raise SystemExit(0 if check() else 1)
