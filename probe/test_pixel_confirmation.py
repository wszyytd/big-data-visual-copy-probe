from unittest import TestCase

import numpy as np

from run_pixel_confirmation import MEAN_PIXEL, match_calibration
from run_replay import BASELINE, predictions


class PixelConfirmationTests(TestCase):
    def test_matches_exact_copy_count_and_minimizes_retake_accepts(self):
        targets = np.array([0, 1, 2, 3, -1, -1])
        indices = np.array([0, 1, 2, 3, 0, 1])
        scores = {BASELINE: np.array([0.9, 0.8, 0.7, 0.6, 0.85, 0.65]),
                  MEAN_PIXEL: np.array([0.9, 0.8, 0.7, 0.6, 0.75, 0.55])}
        count, thresholds, metrics = match_calibration(scores, indices, targets, 0.5)
        self.assertEqual(count, 2)
        self.assertEqual(thresholds, {BASELINE: 0.8, MEAN_PIXEL: 0.8})
        self.assertEqual(metrics[BASELINE]["negative_queries_accepted"], 1)
        self.assertEqual(metrics[MEAN_PIXEL]["negative_queries_accepted"], 0)

    def test_skips_unreachable_count_and_never_accepts_missing_evidence(self):
        targets = np.array([0, 1, 2, -1])
        indices = np.array([0, 1, 2, 0])
        scores = {BASELINE: np.array([0.9, 0.8, 0.7, 0.6]),
                  MEAN_PIXEL: np.array([0.9, 0.9, -np.inf, 0.6])}
        count, thresholds, metrics = match_calibration(scores, indices, targets, 0.9)
        self.assertEqual(count, 2)
        self.assertEqual(metrics[BASELINE]["correct_source_matches"], metrics[MEAN_PIXEL]["correct_source_matches"])
        self.assertEqual(predictions(scores[MEAN_PIXEL], indices, thresholds[MEAN_PIXEL]).tolist(), [0, 1, -1, -1])
