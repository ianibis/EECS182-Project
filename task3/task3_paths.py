"""Resolve checkout outputs separately from existing research inputs."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from EECS182_NHP_data_loader import Paths

DATA_ROOT = Path(os.environ.get('TASK3_DATA_ROOT') or REPO).expanduser().resolve()
GRU_RESULTS = REPO / 'task3_results' / 'gru'
MLP_RESULTS = REPO / 'task4_results' / 'MLP'
GRU_ARCHIVED_WEIGHTS = GRU_RESULTS / 'sample_weights'
MLP_ARCHIVED_WEIGHTS = MLP_RESULTS / 'sample_weights'


def feature_root(root):
    if (root / 'exports').is_dir() or (root / 'export_outputs').is_dir():
        return root
    if root == REPO or (root / 'data').is_dir():
        return root / 'data'
    return root


def data_paths(root):
    features = feature_root(root)
    # A mixed checkout uses the full layout, as Task 5 expects.
    if not (features / 'exports').is_dir() and (features / 'export_outputs').is_dir():
        exports = features / 'export_outputs'
        parrm = features / 'parrm_outputs' / 'parrm_h5'
        kinematics = features / 'kinematics_v3' / 'bins50ms'
        export_dir, trial_dir = exports / 'h5_export_outputs', exports / 'trials'
    else:
        exports = features / 'exports'
        parrm = features / 'parrm' / 'parrm_h5_LFPs'
        kinematics = features / 'kinematics_bins50ms' / 'bins50ms'
        export_dir, trial_dir = exports / 'export_h5_LFPs', exports / 'export_trials'
    return Paths(root=str(features), export_dir=str(export_dir), trial_dir=str(trial_dir),
                 parrm_dir=str(parrm), kin_dir=str(kinematics))


def metadata_path(root, name):
    external = root / name
    return external if external.is_file() else REPO / name


def stored_path(root, relative):
    path = root / relative
    return path if path.is_file() else feature_root(root) / relative


def gru_artifact(group, name, root=DATA_ROOT):
    if group == 'checkpoints':
        local = GRU_RESULTS / 'training' / 'checkpoints' / name
    else:
        local = GRU_RESULTS / group / name
    if local.is_file():
        return local
    archived = root / 'results' / 'task3'
    if group.endswith('checkpoints'):
        bundled = GRU_ARCHIVED_WEIGHTS / name
        if bundled.is_file():
            return bundled
        archived /= 'checkpoints'
    return archived / name


def mlp_checkpoint(run):
    local = MLP_RESULTS / run / 'checkpoint.pt'
    legacy = MLP_RESULTS.with_name('mlp') / run / 'checkpoint.pt'
    archived = DATA_ROOT / 'Task4' / 'results'
    for path in (local, legacy, MLP_ARCHIVED_WEIGHTS / run / 'checkpoint.pt',
                 archived / 'MLP' / run / 'checkpoint.pt'):
        if path.is_file():
            return path
    return archived / 'mlp' / run / 'checkpoint.pt'
