import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.audio.chunking import split_at_quiet_points, split_wav_file
from app.audio.decode import decode_to_wav16k, read_wav16k, write_wav16k
from app.audio.formats import SUPPORTED_EXTENSIONS, is_supported
from app.storage.paths import test_audio_path

SR = 16000


class AudioTests(unittest.TestCase):
    def test_supported_formats(self):
        for ext in (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mkv"):
            self.assertIn(ext, SUPPORTED_EXTENSIONS)
            self.assertTrue(is_supported("file" + ext))

    def test_split_short_audio_single_piece(self):
        samples = np.zeros(SR * 5, dtype=np.float32)
        self.assertEqual(split_at_quiet_points(samples, SR, max_sec=29.0), [(0, SR * 5)])

    def test_split_long_audio_limits(self):
        rng = np.random.default_rng(0)
        samples = (rng.standard_normal(SR * 70) * 0.05).astype(np.float32)
        ranges = split_at_quiet_points(samples, SR, max_sec=29.0, min_sec=12.0)
        self.assertGreaterEqual(len(ranges), 3)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(samples))
        for (a, b), (c, d) in zip(ranges, ranges[1:]):
            self.assertEqual(b, c)
        for a, b in ranges:
            self.assertLessEqual((b - a) / SR, 29.0 + 1e-6)

    def test_split_wav_file_on_real_audio(self):
        src = test_audio_path()
        self.assertTrue(src.exists(), "test audio asset missing")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "in.wav"
            decode_to_wav16k(str(src), str(wav))
            chunks = split_wav_file(str(wav), str(Path(tmp) / "chunks"), max_sec=3.0, min_sec=1.0)
            self.assertGreaterEqual(len(chunks), 1)
            for chunk in chunks:
                self.assertTrue(Path(chunk.wav_path).exists())
                self.assertGreater(len(read_wav16k(chunk.wav_path)), 0)

    def test_wav_roundtrip(self):
        samples = np.linspace(-0.5, 0.5, SR, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "a.wav")
            write_wav16k(path, samples)
            back = read_wav16k(path)
            self.assertEqual(len(back), len(samples))
            self.assertLess(float(np.max(np.abs(back - samples))), 1e-3)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_decode_does_not_modify_source(self):
        src = test_audio_path()
        before = src.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.wav"
            decode_to_wav16k(str(src), str(out))
            self.assertEqual(out.stat().st_size > 44, True)
        self.assertEqual(src.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
