import unittest

import numpy as np

from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForceAlignProcessor


class TimestampOrderTest(unittest.TestCase):
    def setUp(self):
        self.processor = Qwen3ForceAlignProcessor()

    def test_ordered_timestamps_keep_ties_and_integer_output(self):
        times = np.array([0.0, 40.5, 40.5, 120.0])
        result = self.processor.fix_timestamp(times)
        self.assertEqual(result, [0, 40, 40, 120])
        self.assertTrue(all(isinstance(t, int) for t in result))

    def test_empty_alignment_has_no_intervals(self):
        self.assertEqual(self.processor.parse_timestamp([], np.array([])), [])

    def test_backwards_timestamp_is_still_repaired(self):
        times = np.array([0, 20, 10, 40])
        self.assertEqual(self.processor.fix_timestamp(times), [0, 20, 20, 40])
