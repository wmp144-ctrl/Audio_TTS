import unittest

import numpy as np

from app.adapters.fastconformer import FIXED_FRAMES, N_MELS, compute_features


class FastConformerFeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.mel = np.abs(rng.standard_normal((N_MELS, 257))).astype(np.float32) * 0.01

    def test_shape_and_valid_frames_for_20s(self):
        samples = np.zeros(16000 * 20, dtype=np.float32)
        feats, valid = compute_features(samples, self.mel)
        self.assertEqual(feats.shape, (N_MELS, FIXED_FRAMES))
        self.assertEqual(valid, 2001)
        self.assertEqual(feats.dtype, np.float32)

    def test_short_input_pads_with_zeros(self):
        rng = np.random.default_rng(2)
        samples = (rng.standard_normal(16000) * 0.1).astype(np.float32)
        feats, valid = compute_features(samples, self.mel)
        self.assertEqual(feats.shape, (N_MELS, FIXED_FRAMES))
        self.assertEqual(valid, 16000 // 160 + 1)
        # padded frames are exactly zero
        self.assertTrue(np.all(feats[:, valid:] == 0.0))
        self.assertTrue(np.all(np.isfinite(feats[:, :valid])))

    def test_very_short_input_does_not_crash(self):
        feats, valid = compute_features(np.zeros(100, dtype=np.float32), self.mel)
        self.assertEqual(feats.shape, (N_MELS, FIXED_FRAMES))
        self.assertEqual(valid, 1)


if __name__ == "__main__":
    unittest.main()
