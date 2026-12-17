import numpy as np
from scipy.signal import welch

FRAME_S = 0.02
FEATURE_NAMES = ("noise_floor_db", "rolloff_khz", "flatness_db", "decay_db_per_s")
FEATURE_SCALE = np.array([4.0, 1.0, 3.0, 25.0])
QUIET_SHARE = 0.25
MIN_QUIET_S = 0.15


def frame_db(audio: np.ndarray, sr: int) -> np.ndarray:
    size = int(FRAME_S * sr)
    count = len(audio) // size
    if count == 0:
        return np.array([-120.0])
    frames = audio[: count * size].reshape(count, size)
    power = np.mean(np.square(frames), axis=1)
    return 10 * np.log10(power + 1e-12)


def noise_floor_db(audio: np.ndarray, sr: int) -> float:
    return float(np.percentile(frame_db(audio, sr), 10))


def _spectrum(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    return welch(audio, fs=sr, nperseg=min(512, len(audio)))


def rolloff_khz(audio: np.ndarray, sr: int, share: float = 0.995) -> float:
    freqs, power = _spectrum(audio, sr)
    cumulative = np.cumsum(power) / max(power.sum(), 1e-12)
    index = min(int(np.searchsorted(cumulative, share)), len(freqs) - 1)
    return float(freqs[index] / 1000)


def flatness_db(audio: np.ndarray, sr: int) -> float:
    _, power = _spectrum(audio, sr)
    power = power + 1e-14
    ratio = np.exp(np.mean(np.log(power))) / np.mean(power)
    return float(10 * np.log10(ratio))


def decay_db_per_s(audio: np.ndarray, sr: int) -> float:
    levels = frame_db(audio, sr)
    slopes = np.diff(levels) / FRAME_S
    falling = slopes[slopes < -5.0]
    return float(np.median(falling)) if falling.size else -50.0


def quiet_samples(audio: np.ndarray, sr: int) -> np.ndarray:
    size = int(FRAME_S * sr)
    count = len(audio) // size
    if count < 4:
        return audio
    frames = audio[: count * size].reshape(count, size)
    levels = 10 * np.log10(np.mean(np.square(frames), axis=1) + 1e-12)
    keep = max(1, int(count * QUIET_SHARE))
    quiet = frames[np.argsort(levels)[:keep]]
    return quiet.reshape(-1)


def feature_vector(audio: np.ndarray, sr: int) -> np.ndarray:
    quiet = quiet_samples(audio, sr)
    if len(quiet) < MIN_QUIET_S * sr:
        quiet = audio
    return np.array(
        [
            noise_floor_db(audio, sr),
            rolloff_khz(quiet, sr),
            flatness_db(quiet, sr),
            decay_db_per_s(audio, sr),
        ]
    )


def feature_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm((a - b) / FEATURE_SCALE))
