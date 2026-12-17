import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def make_wav(tmp_path):
    def build(name: str, seconds: float = 6.0, sr: int = 16000, ext: str = "wav"):
        path = tmp_path / f"{name}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        sf.write(str(path), rng.normal(0, 0.1, int(seconds * sr)), sr)
        return path

    return build
