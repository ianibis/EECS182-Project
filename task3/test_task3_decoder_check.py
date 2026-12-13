"""Regression tests for archive replay coverage and score checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task3_decoder_check import compare


class DecoderCheckTest(unittest.TestCase):
    def test_comparison_status_and_reason(self):
        expected = pd.DataFrame([dict(split='test', session='recording', dataset='off',
                                      condition='no_stim', off_reference='recording', run='off')])
        measured = expected.assign(n_bins=20, r2=0.3)
        with TemporaryDirectory() as directory:
            archive = Path(directory) / 'sessions.csv'
            measured.to_csv(archive, index=False)
            for scores, reference, status, reason in (
                (measured, archive, 'PASS', ''),
                (measured.iloc[:0], archive, 'FAIL', 'Expected score missing'),
                (measured.assign(r2=float('nan')), archive, 'FAIL', 'Nonfinite R²'),
                (measured.assign(n_bins=19), archive, 'FAIL', 'Scored-bin count differs'),
                (measured.assign(r2=0.31), archive, 'FAIL', 'R² difference exceeds tolerance'),
                (measured, Path(directory) / 'absent.csv', 'FAIL', 'Missing archived score'),
            ):
                with self.subTest(reason=reason):
                    result = compare(expected, scores, reference).iloc[0]
                    self.assertEqual(result.status, status)
                    self.assertTrue(result.reason.startswith(reason), result.reason)


if __name__ == '__main__':
    unittest.main()
