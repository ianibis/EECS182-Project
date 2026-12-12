# Task 5: in-context transformers

The transformer scripts run on the six sessions in this repository. The Box folder is only needed to repeat the
full experiment. Plan: [DESIGN.md](DESIGN.md). Results: [RESULTS.md](RESULTS.md).

## Run it on the repository's data

You need Python 3.12 and [Git LFS](https://git-lfs.com). A GPU is optional. Run everything from the repository root:

```bash
git lfs install && git lfs pull                       # the PARRM files are stored with Git LFS
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python task5/task5_repo_data.py --check     # score the saved transformers
.venv/bin/python task5/task5_repo_data.py --train 100 # run the training code for 100 steps
.venv/bin/python task5/test_task5.py                  # unit tests of the simulator, sampler and model
```

`--check` scores the 5 seeds of the three transformers, and the labels-only baseline, on two test sessions with
stimulation: `Butters-250520-101021` (3 Hz) and `Butters-250530-103648` (20 Hz). It compares each R² with the value
saved from the full experiment and ends with `PASS` or `FAIL`. All 680 scores match exactly on an RTX 4090 (under
1 minute) and to within 0.0012 on a CPU (about 4 minutes with 8 threads).

`--train` trains the final model (ridge calibration and time jitter) on the one training session in the repository.
To train the original transformer instead, use `task5/task5_train.py --name demo --iterations 100`.

New files go to `data/task5_partial/`, which Git ignores, so the committed results are never overwritten.

## What six sessions can and cannot show

| Split | No stimulation | Stimulation |
|---|---|---|
| Training | `250522-095740` | none |
| Validation | `250523-095602` | none |
| Test | `250520-095355`, `250530-102909` | `250520-101021`, `250530-103648` |

- **Can:** confirm that the saved models give the reported scores on these two sessions, and that training runs.
- **Cannot:** reproduce the paper's averages, which use 14 test sessions, or retrain the reported models, which used
  13 training sessions.
- **Checkpoint selection differs.** The reported models were selected on validation sessions with stimulation. The
  repository has none, so a training run here is scored on its validation session without stimulation.
- **The labels-only baseline is loaded, not refit.** It needs all 13 training sessions, so its fitted values are
  saved in `task5_results/labels_only_fit.json`.

Scripts that need more sessions stop and say how many are missing.

## Run it on the full dataset

Set `TASK3_DATA_ROOT` to the folder with all 70 sessions, build the trial cache once, then follow Section 10 of
[RESULTS.md](RESULTS.md):

```bash
export TASK3_DATA_ROOT="/path/to/full/dataset"
.venv/bin/python task5/task5_data.py
```
