# Task 4: MLP decoder

The MLP uses the same 315 features per bin and fingertip velocity targets
as the GRU. A shared 48-unit projection feeds a causal 20-bin window into
a 64-unit hidden layer and a two-axis velocity-residual readout. The
training objective retains the speed and direction heads. There are
76,932 parameters per checkpoint.

## Check archived MLP scores

Run from a sample-only checkout. Set MLP_CHECKPOINT to the trusted original
OFF checkpoint and run:

    python -B task4/MLP/task4_mlp_repo_data.py --check --checkpoint "$MLP_CHECKPOINT"

The default checks the OFF-trained model on the test split against the
committed OFF-only scores. Use --split val for OFF validation. To check all
three checkpoints, use --checkpoint-dir with the archived directory that
contains off/, on_1x/ and on_10x/. It also looks there for the split's
sessions.csv. Use --archive to supply a matching score table if needed.

The check prints the location of a new report directory with check.csv,
summary.txt and the evaluation tables. Use --output to choose a fresh
directory. Scored-bin counts must match exactly and the absolute R²
difference must be at most 0.0001. Missing optional 10× and PARRM inputs
appear as skipped. A missing or invalid expected score exits with status 1.
At least one comparison must pass.

## Public sample verification

Run in a sample-only checkout or set TASK3_DATA_ROOT to a separate
sample-only data root. With TASK3_DATA_ROOT unset, the loader uses the
full layout under data/exports/ when present and falls back to the sample
under data/export_outputs/. The sample uses the 315-input, 19-lag MLP
with 76,932 parameters. Set MLP_CHECKPOINT_DIR
to the trusted archive directory containing off, on_1x, and on_10x
subdirectories, each with checkpoint.pt. For same-day OFF comparison with
all three models, use the matching archived sessions.csv with --archive.

    git lfs pull --include="data/parrm_outputs/parrm_h5/Butters-250520-101021.h5,data/parrm_outputs/parrm_h5/Butters-250530-103648.h5" --exclude=""
    work=$(mktemp -d)
    python -B task4/MLP/task4_mlp_train.py --sample --epochs 2 --device cpu --output "$work/train"
    python -B task4/MLP/task4_mlp_evaluate.py --sample --split val --checkpoint-dir "$MLP_CHECKPOINT_DIR" --output "$work/val"
    python -B task4/MLP/task4_mlp_evaluate.py --sample --split test --checkpoint-dir "$MLP_CHECKPOINT_DIR" --output "$work/test"
    python -B task4/MLP/task4_mlp_evaluate_off.py --sample --split test --checkpoint "$MLP_CHECKPOINT_DIR/off/checkpoint.pt" --output "$work/off-test"

Sample training and validation use one OFF recording each. The public
sample has no ON training or validation recordings. Test inference uses the
original checkpoint weights, with 20 same-day OFF calibration trials and
30 disjoint query trials. The matched ON-context experiment uses a separate
protocol. Sample scores, training checkpoints and generated PARRM
high-band caches go into fresh directories outside the checkout.

## Run from the repository root

```sh
python -m pip install -r requirements.txt
export TASK3_DATA_ROOT="/path/to/Box/project"

python -B task4/MLP/task4_mlp_train.py --run all --device cpu
python -B task4/MLP/task4_mlp_evaluate.py --split val
python -B task4/MLP/task4_mlp_evaluate.py --split test
python -B task4/MLP/task4_mlp_evaluate.py --split val --ablation
python -B task4/MLP/task4_mlp_evaluate.py --split test --ablation
python -B task4/MLP/task4_mlp_evaluate_off.py --split val
python -B task4/MLP/task4_mlp_evaluate_off.py --split test
```

`task4_mlp_train.py` trains the OFF model and paired real 1× and semi-synthetic
10× ON models. Use `--run off` or `--run on` to select a subset. Training uses
the saved splits, AdamW, the archived multitask objective, seed 1 and
validation-gain early stopping. It computes the sequence-specific behavioral
profile from training trials by default. To reproduce the archived OFF
profile exactly, add `--gru-checkpoint`, or pass an explicit checkpoint path
after that flag. MLP weights initialize independently.

`task4_mlp_evaluate.py` reads three MLP checkpoints. Run the Task 3 GRU
evaluator first to generate the local GRU comparator CSVs, or supply the
existing Box GRU result tree. `task4_mlp_evaluate_off.py` needs only the OFF
checkpoint. It uses fixed calibration settings and includes the GRU CSV
comparison only with `--compare-gru`. Both scripts use 20 same-day OFF
calibration trials and 30 disjoint query trials per session. Task 4.1's ON
calibration draws are separate from these commands.

The standard run reports full fine-tuning with OFF-fitted time correction.
`--ablation` scores frozen, ridge-readout, and full fine-tuned models with
and without that correction. Inputs are the held-out OFF, recorded 1× ON,
semi-synthetic 10× ON, and PARRM-cleaned original ON features. When cleaned
high-band features are missing, run the GRU evaluator first to generate
a local cache. See the [file map](../../EECS182_file_map_261117.md).

Training CSVs and checkpoints go to `task4_results/MLP/{off,on_1x,on_10x}/`.
Evaluation writes `sessions.csv` and `aggregate.csv` within validation and
test subdirectories. Ablation and OFF-only results have separate
subdirectories. The archived OFF-trained MLP scores 0.186438 on validation
OFF queries and 0.206771 on test OFF queries. Compare new scores with the
archived CSVs using matching study conditions.
