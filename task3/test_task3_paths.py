"""Regression checks for the shared Task 3 and Task 5 data resolver."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from task3.task3_paths import data_paths


class DataPathsTest(unittest.TestCase):
    def test_recording_layout(self):
        full = ("exports/export_h5_LFPs", "exports/export_trials",
                "parrm/parrm_h5_LFPs", "kinematics_bins50ms/bins50ms")
        sample = ("export_outputs/h5_export_outputs", "export_outputs/trials",
                  "parrm_outputs/parrm_h5", "kinematics_v3/bins50ms")
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            for name, nested, layouts, expected in (
                ("checkout-with-both", True, ("exports", "export_outputs"), full),
                ("checkout-full-only", True, ("exports",), full),
                ("checkout-sample-only", True, ("export_outputs",), sample),
                ("explicit-full-root", False, ("exports", "export_outputs"), full),
                ("explicit-box-or-sample-root", False, ("export_outputs",), sample),
            ):
                with self.subTest(layout=name):
                    root = base / name
                    data = root / "data" if nested else root
                    for layout in layouts:
                        (data / layout).mkdir(parents=True)
                    paths = data_paths(root)
                    self.assertEqual(Path(paths.root), data)
                    self.assertEqual(
                        tuple(map(Path, (paths.export_dir, paths.trial_dir, paths.parrm_dir, paths.kin_dir))),
                        tuple(data / path for path in expected),
                    )


if __name__ == "__main__":
    unittest.main()
