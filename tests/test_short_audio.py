import unittest

import numpy as np

from qwen_asr.inference.utils import MIN_ASR_INPUT_SECONDS, SAMPLE_RATE, split_audio_into_chunks


class ShortAudioTest(unittest.TestCase):
    def test_short_recording_uses_the_same_padding_as_a_short_tail(self):
        minimum = int(MIN_ASR_INPUT_SECONDS * SAMPLE_RATE)
        full = np.zeros(SAMPLE_RATE, dtype=np.float32)
        for size in (1, 200, minimum - 1, minimum):
            with self.subTest(size=size):
                audio = np.full(size, 0.25, dtype=np.float32)
                [(single, start)] = split_audio_into_chunks(audio, SAMPLE_RATE, 1)
                _, (tail, tail_start) = split_audio_into_chunks(
                    np.concatenate([full, audio]), SAMPLE_RATE, 1, search_expand_sec=0
                )
                self.assertEqual((start, tail_start), (0.0, 1.0))
                self.assertEqual(single.shape, (minimum,))
                np.testing.assert_array_equal(single, tail)
                np.testing.assert_array_equal(single[:size], audio)
                np.testing.assert_array_equal(single[size:], 0)

    def test_empty_waveform_is_not_synthesized_as_silence(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            split_audio_into_chunks(np.array([], dtype=np.float32), SAMPLE_RATE, 1)
