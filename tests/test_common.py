import numpy as np
import pytest

from echo.common.audio import chunk, load_audio, normalize_peak, random_crop
from echo.common.config import load_config
from echo.common.llm import LLMConfig
from echo.common.seed import make_rng, set_seed


def test_load_audio_resamples_to_16k(make_wav):
    path = make_wav("x", seconds=2.0, sr=8000)
    audio = load_audio(path)
    assert audio.shape == (32000,)
    assert audio.dtype == np.float32


def test_normalize_peak():
    audio = np.array([0.0, 0.25, -0.5], dtype=np.float32)
    assert np.isclose(np.abs(normalize_peak(audio)).max(), 0.95)


def test_chunk_overlaps_and_covers_everything():
    audio = np.zeros(16000 * 10, dtype=np.float32)
    pieces = chunk(audio, 16000, window_s=4.0, overlap_s=1.0)
    starts = [start for start, _ in pieces]
    assert starts == [0.0, 3.0, 6.0]
    assert len(pieces[-1][1]) == 16000 * 4


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk(np.zeros(100), 16000, 1.0, 1.0)


def test_random_crop_is_seeded():
    audio = np.arange(1000, dtype=np.float32)
    first = random_crop(audio, 100, make_rng(3))[0]
    second = random_crop(audio, 100, make_rng(3))[0]
    assert first == second


def test_set_seed_makes_numpy_repeatable():
    set_seed(5)
    first = np.random.rand()
    set_seed(5)
    assert first == np.random.rand()


def test_llm_config_file_loads():
    config = load_config("configs/llm.yaml", LLMConfig)
    assert config.fallback_order[0] == "groq"
