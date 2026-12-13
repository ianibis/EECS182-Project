# GRU and MLP on the repository sample

From the checkout root after completing the repository setup, run:

    python run_gru_mlp_sample.py

The runner reads the six sessions in the checkout's data/ directory. It runs
two CPU training epochs for each OFF model, verifies the original GRU ensemble
and three original MLP checkpoints on the sample test and validation splits,
and produces the sample training, validation and inference plots. It prints a
fresh output directory with separate GRU and MLP reports. Use --checks-only
for archived replay without training or plotting.

The dedicated checks can also run independently:

    python -B task3/task3_gru_repo_data.py --check
    python -B task4/MLP/task4_mlp_repo_data.py --check
    python -B task4/MLP/task4_mlp_repo_data.py --check --all-models

The original weights live under task3_results/gru/sample_weights/ and
task4_results/MLP/sample_weights/. Training writes its new checkpoints to the
fresh output directory. The second command checks the OFF-trained MLP. The third checks the original
OFF, recorded 1× ON, and 10× ON checkpoints against the corresponding
sample reference rows in task4_results/MLP/sample_reference/. Each command
accepts --split val. The checks write check.csv and summary.txt to a fresh
directory and pass when all planned scores match their archived R² within
0.0001 and the scored-bin counts match exactly.

The sample has one OFF training day, one OFF validation day and two matched
OFF/ON test days. The archived ON checkpoints can score the sample's held-out
queries. Training ON models or selecting ON calibration settings requires
the full dataset. Inference uses 20 same-day OFF calibration trials and
30 disjoint query trials. The sample plots report this protocol separately
from the paper's matched-context figures.

If Git LFS has left PARRM files as pointers, the checks report those
comparisons as skipped and continue with the available variants. Fetch the
repository's sample PARRM recordings to include the cleaned comparisons:

    git lfs pull --include="data/parrm_outputs/parrm_h5/Butters-250520-101021.h5,data/parrm_outputs/parrm_h5/Butters-250530-103648.h5" --exclude=""
