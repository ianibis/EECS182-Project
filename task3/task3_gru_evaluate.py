"""Evaluate Task 3's saved GRU ensemble with same-day OFF calibration."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import task3_gru_core as gru
import task3_sample as sample_inputs
from task3_paths import DATA_ROOT, GRU_RESULTS, gru_artifact

ROOT = DATA_ROOT

CHECKPOINT = gru_artifact('checkpoints',
    'task3_gru_multitask_v1_augmented_all_lags19_h64_seed1_seljoint_cd0.1_sw0.2_dw0.2.pt'
)
SCORES = ['r2_vx', 'r2_vy', 'r2', 'r2_time', 'neural_gain',
          'r2_time_adapted', 'gain_over_adapted_time']


ON_SOURCES = (('on_1x', 'recorded'), ('on_10x', 'amp10'), ('on_parrm', 'parrm'))


def parrm_high_path(root, session, source):
    path = gru.high_band_path(root, session, source)
    if source != 'parrm' or path.is_file():
        return path
    archived = root / 'Task4' / 'results' / 'feature_cache' / path.name
    if archived.is_file():
        return archived
    return GRU_RESULTS / 'feature_cache' / 'hf200_400_parrm' / path.name


def query_sources(off, on_sessions, off_reference):
    yield off, 'off', 'recorded'
    for session in on_sessions:
        if off_reference[session] == off:
            for dataset, source in ON_SOURCES:
                yield session, dataset, source


def check_inputs(manifest, splits, split, on_sessions, off_sessions, *, sample=False):
    sample_inputs.check_inference_inputs(ROOT, manifest, splits, split, on_sessions, off_sessions,
                                         parrm_high_path, sample=sample)


def evaluate(split, device, *, sample=False, output_dir=None, checkpoint=None):
    manifest, splits = gru.read_project(ROOT)
    paths = gru.paths(ROOT)
    on_sessions, off_sessions = sample_inputs.evaluation_sessions(ROOT, manifest, splits, split,
                                                                 sample=sample)
    if not sample and set(off_sessions) != {s for s in splits['sessions'][split]
                                            if manifest.loc[s, 'condition'] == 'no_stim'}:
        raise ValueError(f'{split}: matched OFF sessions differ from the saved split')
    check_inputs(manifest, splits, split, on_sessions, off_sessions, sample=sample)
    saved, states = gru.load_models(ROOT, checkpoint or CHECKPOINT, device)
    if set(splits['sessions']['test']) & (set(saved['train_sessions']) | set(saved['val_sessions'])):
        raise ValueError('Test sessions overlap checkpoint training or validation sessions')
    if set(saved['val_sessions']) != {s for s in splits['sessions']['val']
                                      if manifest.loc[s, 'condition'] == 'no_stim'}:
        raise ValueError('Checkpoint validation sessions differ from the saved split')
    if list(saved['feature_names']) != [*gru.features.FEATURE_NAMES, 'pow_200_400']:
        raise ValueError('Checkpoint feature definitions differ from Task 3')
    lr, epochs, choices = gru.calibration_settings(ROOT)
    scale = np.asarray(saved['target_scale'], dtype=np.float64)
    profile = {name: np.asarray(data, dtype=np.float32)
               for name, data in saved['profile'].items()}
    config = saved['model_config']
    history = int(saved['n_lags'])
    cache_root = None
    if sample:
        expected_train = {s for s in splits['sessions']['train']
                          if manifest.loc[s, 'condition'] == 'no_stim'
                          and bool(manifest.loc[s, 'touch_available'])}
        if set(saved['train_sessions']) != expected_train:
            raise ValueError('Checkpoint training sessions differ from the saved OFF split')
        if (history != 19 or config['warmup'] != 19 or config['output_size'] != 2
                or sum(p.numel() for p in gru.GRUDecoder(**config).parameters()) != 37316):
            raise ValueError('Checkpoint dimensions differ from the published GRU')
        output_dir = sample_inputs.output_directory(output_dir)
        output_dir.mkdir(parents=True)
        cache_root = output_dir / 'feature_cache'
    print(f'{split} on {device}: {len(off_sessions)} OFF, {len(on_sessions)} ON; '
          f'fine-tune lr={lr}, epochs={epochs}, correction={choices}', flush=True)

    rows = []
    for off in off_sessions:
        feat = gru.session_features(ROOT, off, 'recorded', paths, splits, manifest)
        pool = gru.trial_batch(feat, off, 'pool', paths, splits, manifest, profile, history)
        if len(pool['trial_ids']) != 20:
            raise ValueError(f'{off}: expected 20 eligible OFF calibration trials')
        models = [gru.fit_session(config, states[seed], pool, scale, device, lr, epochs, seed)
                  for seed in gru.SEEDS]
        pool_pred = gru.average(models, pool, device)
        for session, variant, source in query_sources(off, on_sessions, splits['off_reference']):
            if session != off:
                feature_path = parrm_high_path(ROOT, session, source)
                feat = gru.session_features(ROOT, session, source, paths, splits, manifest,
                                            high=feature_path, cache_root=cache_root)
            query = gru.trial_batch(feat, session, 'query', paths, splits, manifest, profile, history)
            if len(query['trial_ids']) != 30:
                raise ValueError(f'{session}: expected 30 eligible query trials')
            comparable = [query['trial_ids'], query['bin_ids'], query['valid']]
            if variant == 'on_1x':
                original = comparable
            elif variant != 'off' and any(not np.array_equal(a, b)
                                          for a, b in zip(original, comparable)):
                raise ValueError(f'{session}: query trial IDs, bins or masks differ across variants')
            pred = gru.average(models, query, device)
            pred = gru.correct_time(pool, pool_pred, query, pred, scale, choices['full'])
            time = gru.correct_time(pool, np.zeros_like(pool_pred), query, np.zeros_like(pred),
                                    scale, choices['time'])
            score = gru.model_scores(session, pred, query, scale)
            time_r2 = gru.model_scores(session, time, query, scale)['r2']
            score.update(split=split, dataset=variant, condition=manifest.loc[session, 'condition'],
                         date=manifest.loc[session, 'date'], off_reference=off,
                         r2_time_adapted=time_r2, gain_over_adapted_time=score['r2'] - time_r2)
            if variant == 'off':
                off_r2 = score['r2']
            score.update(r2_off=off_r2, gap_on_minus_off=score['r2'] - off_r2)
            rows.append(score)
            print(f'{session} {variant}: R²={score["r2"]:.6f}', flush=True)

    data = pd.DataFrame(rows)
    grouped = data.groupby(['split', 'dataset', 'condition'])
    aggregate = grouped[SCORES + ['r2_off', 'gap_on_minus_off']].mean().join(
        grouped.agg(n_sessions=('session', 'size'), n_bins=('n_bins', 'sum'))
    ).reset_index()
    archived = GRU_RESULTS / ('validation' if split == 'val' else 'test')
    output = output_dir if sample else archived
    output.mkdir(parents=True, exist_ok=True)
    if sample:
        sample_inputs.compare_archive(data, archived / 'sessions.csv',
                                      ['split', 'session', 'dataset', 'condition', 'off_reference'])
    data.to_csv(output / 'sessions.csv', index=False)
    aggregate.to_csv(output / 'aggregate.csv', index=False)
    print(aggregate.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--sample', action='store_true', help='Evaluate available matched sample days')
    parser.add_argument('--output', type=Path, help='Fresh output directory for --sample')
    parser.add_argument('--checkpoint', type=Path, help='Path to the trusted archived seed-1 checkpoint')
    args = parser.parse_args()
    if args.sample != (args.output is not None):
        parser.error('--sample and --output must be used together')
    torch.set_num_threads(2)
    evaluate(args.split, args.device, sample=args.sample, output_dir=args.output,
             checkpoint=args.checkpoint)


if __name__ == '__main__':
    main()
