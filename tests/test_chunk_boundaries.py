import unittest

import numpy as np

from qwen_asr.inference.utils import MIN_ASR_INPUT_SECONDS, split_audio_into_chunks


class ChunkBoundaryTest(unittest.TestCase):
    def test_short_target_with_default_search_window(self):
        rate = 100
        samples = np.zeros(3 * rate, dtype=np.float32)
        chunks = split_audio_into_chunks(samples, sr=rate, max_chunk_sec=1)
        offsets = [round(start * rate) for _, start in chunks]
        self.assertEqual(offsets[0], 0)
        self.assertTrue(np.all(np.diff(offsets) >= MIN_ASR_INPUT_SECONDS * rate))
        np.testing.assert_array_equal(np.concatenate([chunk for chunk, _ in chunks]), samples)

    def test_larger_target_still_uses_quiet_region(self):
        samples = np.ones(300, dtype=np.float32)
        samples[115:135] = 0
        chunks = split_audio_into_chunks(samples, sr=100, max_chunk_sec=1, search_expand_sec=0.4)
        self.assertEqual(chunks[1][1], 1.15)
