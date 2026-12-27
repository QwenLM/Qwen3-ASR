import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel


def output(text):
    return [SimpleNamespace(outputs=[SimpleNamespace(text=text)])]


class StreamingRetryTests(unittest.TestCase):
    def setUp(self):
        self.asr = Qwen3ASRModel.__new__(Qwen3ASRModel)
        self.asr.backend = "vllm"
        self.asr.processor = Mock()
        self.asr.processor.apply_chat_template.return_value = "transcribe"
        self.asr.model = Mock()
        self.asr.sampling_params = None
        self.state = self.asr.init_streaming_state(chunk_size_sec=0.01, unfixed_chunk_num=10)

    def test_failed_chunk_stays_buffered_after_a_successful_chunk(self):
        samples = np.linspace(-1, 1, 337, dtype=np.float32)
        self.asr.model.generate.side_effect = [output("first"), RuntimeError("busy"), output("second")]
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.asr.streaming_transcribe(samples, self.state)

        self.assertEqual((self.state.chunk_id, self.state.text), (1, "first"))
        np.testing.assert_array_equal(self.state.audio_accum, samples[:160])
        np.testing.assert_array_equal(self.state.buffer, samples[160:])

        self.asr.streaming_transcribe(samples[:0], self.state)
        self.assertEqual((self.state.chunk_id, self.state.text), (2, "second"))
        np.testing.assert_array_equal(self.state.audio_accum, samples[:320])
        np.testing.assert_array_equal(self.state.buffer, samples[320:])

    def test_failed_tail_can_be_flushed_again(self):
        samples = np.linspace(-1, 1, 80, dtype=np.float32)
        self.asr.model.generate.side_effect = [RuntimeError("busy"), output("final")]
        self.asr.streaming_transcribe(samples, self.state)
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.asr.finish_streaming_transcribe(self.state)

        self.asr.finish_streaming_transcribe(self.state)
        self.assertEqual((self.state.chunk_id, self.state.text), (1, "final"))
        self.assertEqual(self.state.buffer.size, 0)
        np.testing.assert_array_equal(self.state.audio_accum, samples)
