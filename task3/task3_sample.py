"""Input and output checks for opt-in sample runs."""
from pathlib import Path

import h5py
import pandas as pd

import task3_gru_core as gru
from task3_paths import REPO, feature_root, stored_path


ON_SOURCES = (('on_1x', 'recorded'), ('on_10x', 'amp10'), ('on_parrm', 'parrm'))


def query_sources(off, on_sessions, off_reference, selected_sources=None):
    yield off, 'off', 'recorded'
    for session in on_sessions:
        if off_reference[session] == off:
            entries = ON_SOURCES if selected_sources is None else selected_sources[session]
            for dataset, source in entries:
                yield session, dataset, source


def output_directory(path):
    path = Path(path).resolve()
    if path.is_relative_to(REPO):
        raise ValueError('Use a fresh sample output directory outside the checkout')
    return path


def recorded_sessions(root, paths, candidates, *, high_path=None, require_high=True):
    """Ignore absent sessions and fail early for an incomplete available session."""
    high_path = high_path or gru.high_band_path
    available = []
    for session in candidates:
        base = feature_root(root) / 'features' / 'export_none' / f'{session}.h5'
        trials = Path(paths.trial_dir) / f'{session}_trials.csv'
        kinematics = Path(paths.kin_dir) / f'{session}_bins50ms.csv'
        if not any(path.is_file() for path in (base, trials, kinematics)):
            continue
        for path in (base, trials, kinematics):
            if not path.is_file():
                raise FileNotFoundError(f'{session}: incomplete sample input: {path}')
        require_hdf(base)
        if require_high:
            require_hdf(high_path(root, session, 'recorded'))
        available.append(session)
    return available


def require_hdf(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not h5py.is_hdf5(path):
        raise ValueError(f'{path}: expected HDF5 (if an LFS pointer, fetch the file)')


def verify_trials(session, paths, splits, training=False):
    parts, counts = (('train', 'val'), (40, 10)) if training else (('pool', 'query'), (20, 30))
    left, right = (set(gru.trials(session, part, paths, splits).trial) for part in parts)
    if (len(left), len(right)) != counts or left & right:
        raise ValueError(f'{session}: expected disjoint {counts[0]}/{counts[1]} {parts} trials')


def check_inference_inputs(root, manifest, splits, split, on_sessions, off_sessions,
                           high_path, *, sample=False, selected_sources=None):
    """Check the inputs before allowing Task 3 to load or cache features."""
    amp10_sessions = {session for session in on_sessions
                      if selected_sources is None or ('on_10x', 'amp10') in selected_sources[session]}
    metadata = (pd.read_csv(stored_path(root, 'semisynthetic/parrm_amp10/metadata.csv'))
                .set_index('session') if amp10_sessions else None)
    for session in on_sessions + off_sessions:
        if session not in splits['sessions'][split]:
            raise ValueError(f'{session} is outside {split}')
        partition = splits['calibration'][session]
        pool, query = set(partition['pool']), set(partition['query'])
        if len(pool) != 20 or len(query) != 30 or pool & query:
            raise ValueError(f'{session}: expected disjoint 20/30 trial sets')
        sources = ('recorded',)
        if session in on_sessions:
            entries = ON_SOURCES if selected_sources is None else selected_sources[session]
            sources = [source for _, source in entries]
        for source in sources:
            base = feature_root(root) / 'features' / gru.feature_variant(source, root) / f'{session}.h5'
            high = high_path(root, session, source)
            if not base.is_file():
                raise FileNotFoundError(base)
            if high.is_file():
                if sample:
                    require_hdf(high)
            elif source == 'parrm':
                recording = Path(gru.paths(root).parrm_dir) / f'{session}.h5'
                if sample:
                    require_hdf(recording)
                elif not recording.is_file():
                    raise FileNotFoundError(recording)
            else:
                raise FileNotFoundError(high)
            if sample:
                require_hdf(base)
        if session in on_sessions:
            off = splits['off_reference'][session]
            if (manifest.loc[off, 'condition'] != 'no_stim'
                    or manifest.loc[off, 'date'] != manifest.loc[session, 'date']):
                raise ValueError(f'{session}: invalid same-day OFF reference')
        if session in amp10_sessions:
            row = metadata.loc[session]
            if (row.off_reference != off or row.artifact_scale != 10
                    or row.split != split or row.condition != manifest.loc[session, 'condition']):
                raise ValueError(f'{session}: mismatched 10x metadata')
            for column in ('base_features', 'hf_features'):
                path = stored_path(root, row[column])
                if not path.is_file():
                    raise FileNotFoundError(path)
            recording = stored_path(root, f'semisynthetic/parrm_amp10/h5_export_outputs/{session}.h5')
            if not recording.is_file():
                raise FileNotFoundError(recording)


def evaluation_sessions(root, manifest, splits, split, *, sample=False):
    on = [s for s in splits['sessions'][split] if manifest.loc[s, 'condition'] in ('am3hz', 'am20hz')]
    off = [s for s in splits['sessions'][split] if manifest.loc[s, 'condition'] == 'no_stim']
    if not sample:
        return on, list(dict.fromkeys(splits['off_reference'][s] for s in on))

    paths = gru.paths(root)
    on = recorded_sessions(root, paths, on)
    off = recorded_sessions(root, paths, off)
    if not off or not {splits['off_reference'][s] for s in on}.issubset(off):
        raise ValueError(f'{split}: sample evaluation needs the original same-day OFF recordings')
    for session in on + off:
        verify_trials(session, paths, splits)
    if not on:
        print(f'{split}: skipping ON evaluation because this split has no ON sample inputs')
    return on, off



def compare_archive(data, archive_path, keys):
    """Pair session-level rows and expose R² deltas only for matching scored counts."""
    if not archive_path.is_file():
        print(f'Archived comparison unavailable: {archive_path}', flush=True)
        return
    archive = pd.read_csv(archive_path)
    comparison = data.merge(archive[[*keys, 'n_bins', 'r2']], on=keys, how='left',
                            suffixes=('', '_archive'), validate='one_to_one')
    comparison['delta_r2'] = (comparison.r2 - comparison.r2_archive).where(
        comparison.n_bins.eq(comparison.n_bins_archive))
    print(comparison[[*keys, 'n_bins', 'r2', 'n_bins_archive', 'r2_archive', 'delta_r2']]
          .to_string(index=False), flush=True)
