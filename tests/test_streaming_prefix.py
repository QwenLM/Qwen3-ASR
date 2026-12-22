import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel


class ByteTokenizer:
    # A rollback can land between two tokens of one UTF-8 character.
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


class TestStreamingPrefix(unittest.TestCase):
    def check_prefix(self, previous, rollback, expected, warmup=1):
        for tail in (False, True):
            with self.subTest(tail=tail):
                processor = Mock(tokenizer=ByteTokenizer())
                processor.apply_chat_template.return_value = "prompt:"
                model = Mock()
                model.generate.side_effect = [
                    [SimpleNamespace(outputs=[SimpleNamespace(text=text)])]
                    for text in (previous, "done")
                ]
                asr = Qwen3ASRModel(backend="vllm", model=model, processor=processor)
                state = asr.init_streaming_state(
                    unfixed_chunk_num=warmup, unfixed_token_num=rollback
                )
                samples = np.zeros(2 * state.chunk_size_samples - int(tail), dtype=np.float32)
                asr.streaming_transcribe(samples, state)
                asr.finish_streaming_transcribe(state)

                self.assertEqual(model.generate.call_count, 2)
                request = model.generate.call_args.args[0][0]
                self.assertEqual(request["prompt"], "prompt:" + expected)
                self.assertEqual(state.text, expected + "done")

    def test_rollback_across_multibyte_character(self):
        self.check_prefix("start好!", 2, "start")

    def test_rollback_entire_transcript(self):
        self.check_prefix("Hi", 5, "")

    def test_keep_complete_prefix(self):
        self.check_prefix("start好!", 1, "start好")

    def test_ignore_prefix_during_warmup(self):
        self.check_prefix("hello", 1, "", warmup=2)
