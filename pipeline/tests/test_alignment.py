import unittest

import numpy as np

from pipeline_utils import detect_sync_events, match_events_one_to_one, robust_affine_fit


class AlignmentTests(unittest.TestCase):
    def test_detect_sync_events_groups_pulse_bursts(self):
        fs = 100
        sync = np.zeros(12 * fs, dtype=bool)
        sync[[2 * fs, 2 * fs + 10, 7 * fs, 7 * fs + 10]] = True

        events = detect_sync_events(sync, fs)

        np.testing.assert_allclose(events, [2.0, 7.0])

    def test_matching_is_one_to_one(self):
        ephys = np.array([10.0, 20.0])
        behavior = np.array([10.1, 10.2, 20.1])

        ephys_indices, behavior_indices = match_events_one_to_one(
            ephys, behavior, shift_s=0.0, max_diff_s=1.0
        )

        np.testing.assert_array_equal(ephys_indices, [0, 1])
        np.testing.assert_array_equal(behavior_indices, [0, 2])
        self.assertEqual(len(np.unique(ephys_indices)), len(ephys_indices))
        self.assertEqual(len(np.unique(behavior_indices)), len(behavior_indices))

    def test_robust_fit_rejects_outlier(self):
        x = np.arange(20, dtype=float) * 10.0
        y = 1.00002 * x + 2.0
        y[8] += 1.0

        a, b, residuals, inliers = robust_affine_fit(
            x,
            y,
            outlier_sigma=4.0,
            min_residual_tolerance_s=0.05,
        )

        self.assertFalse(inliers[8])
        self.assertEqual(int(inliers.sum()), 19)
        self.assertAlmostEqual(a, 1.00002, places=8)
        self.assertAlmostEqual(b, 2.0, places=8)
        self.assertGreater(abs(residuals[8]), 0.9)


if __name__ == "__main__":
    unittest.main()
