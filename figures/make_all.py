import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEEDS_FULL_DATASET = {
    "plot_data_pipeline_diagram.py",
    "plot_diagnostics.py",
    "plot_eegnet_results.py",
    "plot_eval_metrics_by_day.py",
    "plot_parameter_sweeps.py",
}
NEEDS_TEAM_INPUTS = {f"plot_figure{n}.py" for n in range(1, 6)}

local_sessions = list((ROOT / "data" / "export_outputs" / "h5_export_outputs").glob("*.h5"))
has_full_dataset = "TASK3_DATA_ROOT" in os.environ or len(local_sessions) > 6
(HERE / "output").mkdir(exist_ok=True)

failed = []
for script in sorted(HERE.glob("plot_*.py")):
    if script.name in NEEDS_TEAM_INPUTS and not (HERE / "source_data").exists():
        print(f"skip {script.name}: needs figures/source_data/ and figures/assets/")
        continue
    if script.name in NEEDS_FULL_DATASET and not has_full_dataset:
        print(f"skip {script.name}: needs the full dataset (set TASK3_DATA_ROOT)")
        continue
    print(f"run  {script.name}", flush=True)
    env = {**os.environ, "MPLBACKEND": "Agg", "SOURCE_DATE_EPOCH": "0"}
    if subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env).returncode:
        failed.append(script.name)

if failed:
    sys.exit(f"failed: {', '.join(failed)}")
