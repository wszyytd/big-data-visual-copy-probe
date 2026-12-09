from unittest import TestCase

import numpy as np

from replay_data import paired_view
from replay_verification import replay_error, tile_parity
from run_replay import calibrate, predictions


class ReplayProbeTests(TestCase):
    def test_both_views_share_crop_and_exclude_warp_padding(self):
        source = np.full((120, 160, 3), 50, dtype=np.uint8)
        source[:, 60:100] = 90
        retake = np.full((120, 160, 3), 140, dtype=np.uint8)
        transform = np.array([[1, 0, 23], [0, 1, 9], [0, 0, 1]], dtype=float)
        digital, captured, box = paired_view(source, retake, transform)
        self.assertEqual(digital.shape, captured.shape)
        self.assertGreaterEqual(box[0], 23)
        self.assertGreaterEqual(box[1], 9)
        self.assertGreaterEqual(digital.min(), 50)
        self.assertTrue((captured == 140).all())

    def test_held_out_pixels_do_not_fit_their_own_exposure(self):
        height, width = 120, 160
        yy, xx = np.indices((height, width))
        reference = ((3 * xx + 5 * yy) % 128).astype(np.float32) / 255
        pattern = tile_parity(height, width)
        query = reference * 0.8 + 0.1
        valid = np.ones(reference.shape, dtype=bool)
        train, test = valid & (pattern == 0), valid & (pattern == 1)
        normal = replay_error(reference, query, train, test, by_tile=True)
        changed = query.copy()
        changed[test] += 0.2
        different = replay_error(reference, changed, train, test, by_tile=True)
        self.assertLess(normal, 1e-5)
        self.assertGreater(different, 0.19)

    def test_calibration_handles_an_unreachable_recall_floor(self):
        scores = np.array([0.8, -np.inf, 0.7])
        indices = np.array([0, 1, 0])
        targets = np.array([0, 1, -1])
        threshold, metrics = calibrate(scores, indices, targets, 1.0)
        self.assertEqual(threshold, 0.8)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["negative_queries_accepted"], 0)
        self.assertEqual(predictions(scores, indices, threshold).tolist(), [0, -1, -1])
