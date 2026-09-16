import unittest

import numpy as np
import pandas as pd

from utils import (
    _IBL_EXPORT_QUALITY_METRICS,
    _IBL_EXPORT_QUALITY_METRIC_GROUPS,
    count_bombcell_invalid_metrics,
    get_bombcell_metric_plan,
    summarize_bombcell_labels,
)


class BombcellQCTests(unittest.TestCase):
    def test_ibl_export_metrics_include_default_query_columns(self):
        self.assertEqual(
            _IBL_EXPORT_QUALITY_METRIC_GROUPS,
            ["amplitude_median", "amplitude_cutoff", "isi_violation"],
        )
        self.assertEqual(
            set(_IBL_EXPORT_QUALITY_METRICS),
            {"amplitude_median", "amplitude_cutoff", "isi_violations_ratio"},
        )

    def test_metric_plan_excludes_unused_pca_metrics(self):
        thresholds = {
            "noise": {
                "num_negative_peaks": {"greater": None, "less": 1},
                "peak_after_to_trough_ratio": {"greater": None, "less": 0.8},
            },
            "mua": {
                "snr": {"greater": 5, "less": None},
                "rp_contamination": {"greater": None, "less": 0.1},
                "amplitude_cutoff": {"greater": None, "less": None},
            },
            "non-somatic": {
                "trough_width": {"greater": 0.0002, "less": None},
            },
        }

        quality, template = get_bombcell_metric_plan(thresholds)

        self.assertEqual(quality, ["snr", "rp_violation"])
        self.assertEqual(template, ["number_of_peaks", "waveform_ratios", "waveform_widths"])
        self.assertNotIn("nearest_neighbor", quality)
        self.assertNotIn("mahalanobis", quality)
        self.assertNotIn("silhouette", quality)
        self.assertNotIn("d_prime", quality)

    def test_nan_metrics_are_reported_without_relabeling(self):
        thresholds = {
            "noise": {
                "num_negative_peaks": {"greater": None, "less": 1},
            },
            "mua": {
                "snr": {"greater": 5, "less": None},
            },
        }
        labels = pd.DataFrame(
            {
                "bombcell_label": ["good", "good", "non_soma_good", "noise"],
            },
            index=[1, 2, 3, 4],
        )
        metrics = pd.DataFrame(
            {
                "num_negative_peaks": [0.0, np.nan, 0.0, 0.0],
                "snr": [10.0, 10.0, np.nan, 10.0],
            },
            index=[1, 2, 3, 4],
        )

        invalid_count = count_bombcell_invalid_metrics(metrics, thresholds)

        self.assertEqual(invalid_count, 2)
        self.assertEqual(
            summarize_bombcell_labels(labels),
            {"good": 3, "mua": 0, "noise": 1},
        )

    def test_missing_required_metric_fails_explicitly(self):
        thresholds = {
            "mua": {
                "snr": {"greater": 5, "less": None},
            },
        }
        labels = pd.DataFrame({"bombcell_label": ["good"]}, index=[1])

        with self.assertRaisesRegex(ValueError, "snr"):
            count_bombcell_invalid_metrics(pd.DataFrame(index=[1]), thresholds)


if __name__ == "__main__":
    unittest.main()
