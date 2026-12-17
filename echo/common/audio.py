from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    return audio.mean(axis=1)


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    divisor = gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    return resample_poly(audio, up, down).astype(np.float32)


def normalize_peak(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    current = float(np.max(np.abs(audio))) if audio.size else 0.0
    if current < 1e-8:
        return audio
    return (audio * (peak / current)).astype(np.float32)


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return resample(to_mono(audio), sr, target_sr)


def load_segment(
    path: str | Path, start_s: float, duration_s: float, target_sr: int = TARGET_SR
) -> np.ndarray:
    info = sf.info(str(path))
    start = int(start_s * info.samplerate)
    frames = int(duration_s * info.samplerate)
    audio, sr = sf.read(
        str(path), start=start, frames=frames, dtype="float32", always_2d=False
    )
    return resample(to_mono(audio), sr, target_sr)


def audio_duration(path: str | Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


def chunk(
    audio: np.ndarray, sr: int, window_s: float, overlap_s: float
) -> list[tuple[float, np.ndarray]]:
    window = int(window_s * sr)
    hop = window - int(overlap_s * sr)
    if hop <= 0:
        raise ValueError("overlap must be smaller than the window")
    chunks = []
    start = 0
    while start < len(audio):
        chunks.append((start / sr, audio[start : start + window]))
        if start + window >= len(audio):
            break
        start += hop
    return chunks


def random_crop(
    audio: np.ndarray, length: int, rng: np.random.Generator
) -> tuple[int, np.ndarray]:
    if len(audio) <= length:
        return 0, audio
    start = int(rng.integers(0, len(audio) - length + 1))
    return start, audio[start : start + length]
