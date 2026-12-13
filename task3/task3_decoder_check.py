"""Plan and report archive replay checks for available sample recordings."""
from pathlib import Path
from tempfile import mkdtemp

import h5py
import numpy as np
import pandas as pd

import task3_gru_core as gru
import task3_sample as sample
from task3_paths import feature_root, stored_path


KEYS = ['split', 'session', 'dataset', 'condition', 'off_reference', 'run']
MAX_R2_DIFFERENCE = 1e-4


def add_arguments(parser):
    parser.add_argument('--check', action='store_true', required=True, help='Replay the archived scores')
    parser.add_argument('--split', choices=('test', 'val'), default='test')
    parser.add_argument('--output', type=Path, help='Fresh report directory. Defaults to a temporary directory.')
    parser.add_argument('--archive', type=Path, help='Override the matching archived sessions.csv')


def optional_input_problem(root, paths, session, source, high_path):
    base = feature_root(root) / 'features' / gru.feature_variant(source, root) / f'{session}.h5'
    if not base.is_file():
        return f'Missing optional {source} features: {base}'
    high = high_path(root, session, source)
    if source == 'amp10':
        for path in (high, stored_path(root, 'semisynthetic/parrm_amp10/metadata.csv'),
                     stored_path(root, f'semisynthetic/parrm_amp10/h5_export_outputs/{session}.h5')):
            if not path.is_file():
                return f'Missing optional 10× input: {path}'
    elif not high.is_file():
        recording = Path(paths.parrm_dir) / f'{session}.h5'
        if not recording.is_file():
            return f'Missing optional PARRM recording: {recording}'
        if not h5py.is_hdf5(recording):
            with recording.open('rb') as stream:
                if stream.read(40).startswith(b'version https://git-lfs'):
                    return f'PARRM data not fetched: {recording}. Run git lfs pull for this file.'
            raise ValueError(f'{recording}: invalid PARRM HDF5 file')
    return None


def make_plan(root, split, runs, high_path):
    manifest, splits = gru.read_project(root)
    paths = gru.paths(root)
    on_sessions, off_sessions = sample.evaluation_sessions(root, manifest, splits, split, sample=True)
    selected = {session: [] for session in on_sessions}
    expected, skipped = [], []

    def rows(session, dataset, off_reference):
        return [dict(split=split, session=session, dataset=dataset,
                     condition=manifest.loc[session, 'condition'], off_reference=off_reference, run=run)
                for run in runs]

    for off in off_sessions:
        expected.extend(rows(off, 'off', off))
    for session in on_sessions:
        off = splits['off_reference'][session]
        for dataset, source in sample.ON_SOURCES:
            planned = rows(session, dataset, off)
            problem = None if source == 'recorded' else optional_input_problem(
                root, paths, session, source, high_path)
            if problem:
                skipped.extend({**row, 'status': 'SKIP', 'reason': problem} for row in planned)
            else:
                selected[session].append((dataset, source))
                expected.extend(planned)
    if not on_sessions:
        skipped.append(dict(split=split, dataset='on', status='SKIP',
                            reason='No ON recordings are available for this split'))
    return pd.DataFrame(expected, columns=KEYS), selected, skipped


def compare(expected, measured, archive):
    """Compare observed scores to the independent plan and the matching archive rows."""
    columns = [*KEYS, 'n_bins', 'r2']
    if archive.is_file():
        saved = pd.read_csv(archive)
        if 'run' not in saved and expected.run.eq('ensemble').all():
            saved = saved.assign(run='ensemble')
        if not set(columns).issubset(saved.columns):
            raise ValueError(f'{archive}: missing columns {sorted(set(columns) - set(saved.columns))}')
        saved = expected.merge(saved[columns], on=KEYS, how='inner')
    else:
        saved = pd.DataFrame(columns=columns)

    actual = measured[columns].assign(duplicate_score=measured.duplicated(KEYS, keep=False))
    saved = saved.assign(duplicate_archive=saved.duplicated(KEYS, keep=False), in_archive=True)
    result = expected.merge(actual.drop_duplicates(KEYS), on=KEYS, how='outer',
                            indicator='coverage', validate='one_to_one')
    result = result.merge(saved.drop_duplicates(KEYS), on=KEYS, how='left',
                          suffixes=('', '_archive'), validate='one_to_one')
    for column in ('r2', 'r2_archive', 'n_bins', 'n_bins_archive'):
        result[column] = pd.to_numeric(result[column], errors='coerce')
    result['absolute_r2_difference'] = (result.r2 - result.r2_archive).abs()
    result['reason'] = ''
    rules = (
        (result.coverage.eq('left_only'), 'Expected score missing from this run'),
        (result.coverage.eq('right_only'), 'Score outside the planned comparisons'),
        (result.duplicate_score.eq(True), 'Duplicate score'),
        (~result.in_archive.eq(True), f'Missing archived score in {archive}'),
        (result.duplicate_archive.eq(True), 'Duplicate archived score'),
        (~np.isfinite(result[['r2', 'r2_archive']]).all(axis=1), 'Nonfinite R²'),
        (~np.isfinite(result[['n_bins', 'n_bins_archive']]).all(axis=1)
         | result.n_bins.le(0) | result.n_bins.ne(result.n_bins_archive), 'Scored-bin count differs'),
        (result.absolute_r2_difference.gt(MAX_R2_DIFFERENCE), 'R² difference exceeds tolerance'),
    )
    for condition, reason in rules:
        result.loc[result.reason.eq('') & condition, 'reason'] = reason
    result['status'] = np.where(result.reason.eq(''), 'PASS', 'FAIL')
    return result.drop(columns=['coverage', 'duplicate_score', 'duplicate_archive', 'in_archive'])


def run_check(args, name, root, runs, high_path, archive, evaluate):
    try:
        if args.output is None:
            output = Path(mkdtemp(prefix=f'eecs182-{name}-check-'))
        else:
            output = sample.output_directory(args.output)
            output.mkdir(parents=True)
    except (OSError, ValueError) as error:
        print(f'FAIL: Could not create a fresh report directory. {error}')
        return 1
    print(f'Check report: {output}', flush=True)

    expected = pd.DataFrame(columns=KEYS)
    measured = None
    skipped = []
    try:
        expected, selected, skipped = make_plan(root, args.split, runs, high_path)
        measured = evaluate(output / 'evaluation', selected)
        comparisons = compare(expected, measured, archive)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        reason = f'{type(error).__name__}: {error}'
        available = measured if measured is not None else expected
        if available.empty:
            available = pd.DataFrame([{'split': args.split}])
        comparisons = available.assign(status='FAIL', reason=reason)
    columns = [*KEYS, 'status', 'reason', 'r2', 'r2_archive',
               'absolute_r2_difference', 'n_bins', 'n_bins_archive']
    report = pd.concat([comparisons, pd.DataFrame(skipped)], ignore_index=True).reindex(columns=columns)
    report.to_csv(output / 'check.csv', index=False)
    counts = report.status.value_counts()
    passed = int(counts.get('PASS', 0))
    failed = int(counts.get('FAIL', 0))
    skipped_count = int(counts.get('SKIP', 0))
    result = 'PASS' if passed and not failed else 'FAIL'
    summary = (f'{name.upper()} {args.split}: {result} — {passed} passed, '
               f'{failed} failed, {skipped_count} skipped\n'
               f'Absolute R² tolerance: {MAX_R2_DIFFERENCE:g}. Scored-bin counts must match exactly.\n'
               f'Archive: {archive}\nReport: {output / "check.csv"}\n')
    reasons = report.loc[report.reason.ne(''), ['status', 'reason']].drop_duplicates()
    if not reasons.empty:
        summary += '\n'.join(f'{row.status}: {row.reason}' for row in reasons.itertuples(index=False)) + '\n'
    (output / 'summary.txt').write_text(summary, encoding='utf-8')
    print(summary, end='')
    return 0 if result == 'PASS' else 1
