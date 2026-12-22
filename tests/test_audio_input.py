import base64
import io
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from qwen_asr.inference.utils import is_probably_base64, normalize_audio_input


def sample_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(
            np.array([-1, 0, 32767, -32768] * 100, dtype="<i2").tobytes()
        )
    return buffer.getvalue()


class TestAudioInput(unittest.TestCase):
    def check_audio(self, audio):
        expected = np.array([-1, 0, 32767, -32768] * 100, dtype=np.float32) / 32768
        np.testing.assert_array_equal(normalize_audio_input(audio), expected)

    def test_raw_base64_with_slashes(self):
        raw = base64.b64encode(sample_wav()).decode("ascii")
        self.assertIn("/", raw)
        self.check_audio(raw)

    def test_audio_data_uri(self):
        self.check_audio(
            "data:audio/wav;base64," + base64.b64encode(sample_wav()).decode("ascii")
        )

    def test_local_wav(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            path.write_bytes(sample_wav())
            self.check_audio(path.as_posix())

    def test_existing_path_made_of_base64_characters(self):
        with patch("os.path.isfile", return_value=True):
            self.assertFalse(is_probably_base64("abc/" * 65 + "file"))
