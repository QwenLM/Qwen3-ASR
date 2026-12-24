import unittest

import numpy as np

from qwen_asr.inference.utils import SAMPLE_RATE, normalize_audio_input


class IntegerWaveformTest(unittest.TestCase):
    def test_mono_integer_resampling_matches_explicit_float_input(self):
        samples = np.array([0, -1024, 2048, 0] * 100, dtype=np.int16)
        for rate in (8000, SAMPLE_RATE, 32000):
            with self.subTest(rate=rate):
                expected = normalize_audio_input((samples.astype(np.float32), rate))
                actual = normalize_audio_input((samples, rate))
                self.assertEqual(actual.dtype, np.float32)
                self.assertEqual(len(actual), len(samples) * SAMPLE_RATE // rate)
                np.testing.assert_array_equal(actual, expected)
