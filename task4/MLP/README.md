# Task 4: MLP decoder

Same 315 features per bin and velocity targets as the GRU. A shared 48-unit projection feeds a causal 20-bin window into a 64-unit hidden layer and a two-axis velocity-residual readout, with speed and direction heads in the training loss. 76,932 parameters per checkpoint.

Run `python -B task4/MLP/task4_mlp_repo_data.py --check --all-models` from the repo root to check the saved MLP checkpoints on the checked-in sample. The [sample guide](../../task3/GRU_MLP_SAMPLE.md) also covers short OFF training and plotting.

The following commands use the full dataset:

```sh
export TASK3_DATA_ROOT=/path/to/full/dataset

python -B task4/MLP/task4_mlp_train.py --run all --device cpu
python -B task4/MLP/task4_mlp_evaluate.py --split val
python -B task4/MLP/task4_mlp_evaluate.py --split test
python -B task4/MLP/task4_mlp_evaluate.py --split val --ablation
python -B task4/MLP/task4_mlp_evaluate.py --split test --ablation
python -B task4/MLP/task4_mlp_evaluate_off.py --split val
python -B task4/MLP/task4_mlp_evaluate_off.py --split test
```

- `task4_mlp_train.py` trains the model without stimulation and paired recorded 1× and semi-synthetic 10× models with stimulation (`--run off` / `--run on` for a subset). It uses the saved splits, AdamW, the archived multitask loss, seed 1, and early stopping on validation gain. Add `--gru-checkpoint [path]` to reproduce the archived behavioral profile exactly.
- `task4_mlp_evaluate.py` reads three MLP checkpoints and needs the GRU comparator CSVs: run the Task 3 GRU evaluator first. `task4_mlp_evaluate_off.py` needs only the checkpoint trained without stimulation; `--compare-gru` adds the GRU comparison.
- Both evaluators calibrate on 20 same-day trials without stimulation and score 30 disjoint query trials per session. This differs from the Task 4.1 draws.
- `--ablation` scores frozen, ridge-readout and fully fine-tuned models, each with and without the time correction fitted without stimulation. Missing PARRM-cleaned high-band features: run the GRU evaluator first to cache them.

Output: training to `task4_results/MLP/{off,on_1x,on_10x}/`; evaluation writes `sessions.csv` and `aggregate.csv` per split. The archived model trained without stimulation scores R² 0.186438 (validation) and 0.206771 (test); compare before replacing published results.
