import numpy as np
import pytest
import soundfile as sf

from qwen_asr.inference.utils import normalize_audio_input


@pytest.mark.parametrize("channels", [1, 2, 12])
def test_local_wav_is_downmixed_without_losing_samples(tmp_path, channels):
    sample_rate = 16000
    waveform = np.linspace(-0.25, 0.25, sample_rate, dtype=np.float32)
    channel_gains = np.arange(1, channels + 1, dtype=np.float32) / channels
    audio = waveform[:, None] * channel_gains
    path = tmp_path / "audio.wav"
    sf.write(path, audio, sample_rate, subtype="FLOAT")

    mono = normalize_audio_input(str(path))

    np.testing.assert_allclose(mono, audio.mean(axis=1), atol=1e-7)
