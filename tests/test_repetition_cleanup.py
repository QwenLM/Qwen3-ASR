import unittest

from qwen_asr.inference.utils import detect_and_fix_repetitions, parse_asr_output


class RepetitionCleanupTest(unittest.TestCase):
    def test_long_accumulated_output_does_not_recurse_per_run(self):
        text = ("ab" * 20 + "|") * 1200 + "done"
        language, cleaned = parse_asr_output(text, user_language="English")
        self.assertEqual(language, "English")
        self.assertEqual(cleaned, "ab|" * 1200 + "done")

    def test_adjacent_runs_and_trailing_partial_pattern(self):
        text = "before " + "ab" * 22 + "你好" * 21 + "你"
        self.assertEqual(detect_and_fix_repetitions(text), "before ab你好你")

    def test_short_runs_are_preserved(self):
        text = "ab" * 19 + " then " + "xyz" * 19
        self.assertEqual(detect_and_fix_repetitions(text), text)

    def test_nonpositive_threshold(self):
        for threshold in (0, -1):
            with self.assertRaises(ValueError):
                detect_and_fix_repetitions("hello", threshold=threshold)
