import unittest
from unittest.mock import Mock, patch

import numpy as np

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel
from qwen_asr.inference.qwen3_forced_aligner import ForcedAlignItem, ForcedAlignResult


class EmptyAlignmentBatchTest(unittest.TestCase):
    def setUp(self):
        self.audio = (np.zeros(16000, dtype=np.float32), 16000)
        self.aligner = Mock()
        self.asr = Qwen3ASRModel("vllm", model=None, processor=None, forced_aligner=self.aligner)

    def test_empty_transcriptions_do_not_call_the_aligner(self):
        self.aligner.align.return_value = []
        with patch.object(self.asr, "_infer_asr", return_value=["language None<asr_text>", "  "]):
            results = self.asr.transcribe([self.audio, self.audio], return_time_stamps=True)

        self.aligner.align.assert_not_called()
        self.assertEqual([(r.text, r.time_stamps) for r in results], [("", None), ("", None)])

    def test_mixed_batch_preserves_alignment_positions(self):
        aligned = ForcedAlignResult(items=[ForcedAlignItem(text="hello", start_time=0.0, end_time=0.5)])
        self.aligner.align.return_value = [aligned]
        with patch.object(self.asr, "_infer_asr", return_value=["", "language English<asr_text>hello"]):
            results = self.asr.transcribe([self.audio, self.audio], return_time_stamps=True)

        self.aligner.align.assert_called_once()
        self.assertEqual(self.aligner.align.call_args.kwargs["text"], ["hello"])
        self.assertIsNone(results[0].time_stamps)
        self.assertEqual(results[1].time_stamps, aligned)
