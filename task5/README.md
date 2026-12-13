# Task 5: in-context transformers

Plan: [DESIGN.md](DESIGN.md). Results: [RESULTS.md](RESULTS.md). Runs on the repo's 6 sessions; GPU optional.

```bash
.venv/bin/python task5/task5_repo_data.py --check     # score the saved transformers
.venv/bin/python task5/task5_repo_data.py --train 100 # 100 training steps of the final model
.venv/bin/python task5/test_task5.py                  # simulator, sampler and model tests
```

`--check` scores 5 seeds of each of the three transformers and the labels-only baseline on `Butters-250520-101021` (3 Hz) and `Butters-250530-103648` (20 Hz), compares every R² with the saved value, and prints `PASS` or `FAIL`. All 680 scores match exactly on an RTX 4090 (under 1 min) and within 0.0012 on CPU (about 4 min, 8 threads). Needs `git lfs pull` for the PARRM files.

`--train` trains the final model (ridge calibration + time jitter) on the one committed training session. For the original transformer: `task5/task5_train.py --name demo --iterations 100`. New files go to `data/task5_partial/` (gitignored).

Six sessions can't reproduce the 14-session averages or the 13-session training. The reported checkpoints were selected on validation sessions with stimulation, which the repo lacks, so a local run is scored on its validation session without stimulation. The labels-only baseline needs all 13 training sessions, so its fit is loaded from `task5_results/labels_only_fit.json`. Scripts that need more sessions say how many are missing.

## Full dataset

```bash
export TASK3_DATA_ROOT=/path/to/full/dataset
.venv/bin/python task5/task5_data.py   # build the trial cache once
```

Then follow Section 10 of [RESULTS.md](RESULTS.md).
