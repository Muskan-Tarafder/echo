import shutil
import subprocess
import tempfile
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

from echo.common.audio import TARGET_SR, resample

ENCODERS = {
    "amr_nb": (
        "libopencore_amrnb",
        ["-ar", "8000", "-ac", "1", "-b:a", "7.95k"],
        "amr",
    ),
    "gsm": ("libgsm", ["-ar", "8000", "-ac", "1"], "gsm"),
    "opus_low": ("libopus", ["-ar", "16000", "-b:a", "8k"], "opus"),
    "mp3_low": ("libmp3lame", ["-b:a", "24k"], "mp3"),
}
TELEPHONE_BAND = (300.0, 3400.0)


@lru_cache(maxsize=1)
def ffmpeg_path() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


@cache
def has_encoder(name: str) -> bool:
    exe = ffmpeg_path()
    if exe is None:
        return False
    result = subprocess.run(
        [exe, "-hide_banner", "-encoders"], capture_output=True, text=True
    )
    return name in result.stdout


def bandpass(audio: np.ndarray, low: float, high: float, sr: int) -> np.ndarray:
    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


def match_rms(audio: np.ndarray, target: float) -> np.ndarray:
    current = rms(audio)
    if current < 1e-8:
        return audio
    return (audio * (target / current)).astype(np.float32)


def emulate_phone(audio: np.ndarray, sr: int) -> np.ndarray:
    narrow = resample(audio, sr, 8000)
    narrow = bandpass(narrow, *TELEPHONE_BAND, 8000)
    levels = 2**7
    quantized = np.round(np.clip(narrow, -1, 1) * levels) / levels
    return resample(quantized.astype(np.float32), 8000, sr)


def run_ffmpeg_codec(audio: np.ndarray, name: str, sr: int) -> np.ndarray:
    encoder, args, suffix = ENCODERS[name]
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "in.wav"
        coded = Path(folder) / f"out.{suffix}"
        decoded = Path(folder) / "back.wav"
        sf.write(str(source), audio, sr)
        base = [ffmpeg_path(), "-y", "-loglevel", "error"]
        subprocess.run(
            base + ["-i", str(source), "-c:a", encoder, *args, str(coded)], check=True
        )
        subprocess.run(
            base + ["-i", str(coded), "-ar", str(sr), "-ac", "1", str(decoded)],
            check=True,
        )
        out, _ = sf.read(str(decoded), dtype="float32")
    return out[: len(audio)]


def apply_codec(audio: np.ndarray, name: str, sr: int = TARGET_SR):
    if name == "none":
        return audio, "none"
    if name == "radio_bandpass":
        radio = bandpass(audio, 400.0, 3000.0, sr)
        return np.tanh(2.5 * radio).astype(np.float32), "scipy"
    encoder = ENCODERS[name][0]
    if has_encoder(encoder):
        return run_ffmpeg_codec(audio, name, sr), "ffmpeg"
    return emulate_phone(audio, sr), "emulated"


def synthetic_rir(rt60: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    length = int(max(rt60, 0.05) * 1.2 * sr)
    times = np.arange(length) / sr
    tail = rng.normal(0, 1, length) * np.exp(-6.9 * times / max(rt60, 0.05))
    tail[: int(0.004 * sr)] = 0.0
    rir = tail * 0.3
    rir[0] = 1.0
    return rir.astype(np.float32)


def apply_room(
    audio: np.ndarray, rt60: float, rng: np.random.Generator, sr: int = TARGET_SR
) -> np.ndarray:
    if rt60 <= 0.1:
        return audio
    wet = fftconvolve(audio, synthetic_rir(rt60, sr, rng))[: len(audio)]
    return match_rms(wet.astype(np.float32), rms(audio))


def mix_background(
    speech: np.ndarray,
    background: np.ndarray,
    start: int,
    end: int,
    snr_db: float,
) -> np.ndarray:
    span = end - start
    repeats = int(np.ceil(span / len(background)))
    clip = np.tile(background, repeats)[:span]
    target = rms(speech) / (10 ** (snr_db / 20))
    scaled = match_rms(clip, target)
    mixed = speech.copy()
    mixed[start:end] += scaled
    return mixed


def add_noise_floor(
    audio: np.ndarray, level_db: float, rng: np.random.Generator
) -> np.ndarray:
    noise = rng.normal(0, 1, len(audio)).astype(np.float32)
    target = rms(audio) / (10 ** (level_db / 20))
    return audio + match_rms(noise, target)
