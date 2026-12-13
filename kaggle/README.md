# Task 4.2 on Kaggle

| File | Does |
|---|---|
| `train_task4_2.py` | all of 4.2 training: model, 5 seeds, plain and synthetic frequencies, scoring |
| `build_dataset.py` | builds `dataset/` (hardlinks): the 36 sessions 4.2 reads plus the code they import |
| `build_kernel.py` | builds `kernel/` (notebook + metadata) with the training script embedded |

The 36 sessions are 14 training and 3 validation sessions without stimulation, 14 test sessions with stimulation, and their 5 same-day references: 3.4 GB instead of 14 GB.

```bash
SMOKE=1 python kaggle/train_task4_2.py   # local: 1 epoch, 1 seed, 1 test session
python kaggle/build_dataset.py
kaggle datasets create -p kaggle/dataset            # first time
kaggle datasets version -p kaggle/dataset -m "..."  # after rebuilding
python kaggle/build_kernel.py
kaggle kernels push -p kaggle/kernel
kaggle kernels status kevinseriousying/task4-2-eegnet-lfp
kaggle kernels output kevinseriousying/task4-2-eegnet-lfp -p kaggle/out
```

Kaggle mounts datasets read-only at `/kaggle/input/datasets/<owner>/<slug>`, so the script finds its data root by searching `/kaggle/input` for `task4/utils.py`. Output goes to `/kaggle/working/task4_2/` and `task4_2_run.zip`:

- `checkpoints/task4_2_{eegnet,eegnet_synthetic_frequencies}_seed{0..4}.pt`
- `training_logs/{eegnet,eegnet_synthetic_frequencies}_seed{0..4}.json`
- `task4_2_eegnet_off.csv`: one row per method, session, seed
- `task4_2_summary.csv`: mean R² per method, with and without stimulation
