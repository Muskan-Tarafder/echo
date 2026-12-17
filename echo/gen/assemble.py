from dataclasses import dataclass

import numpy as np

from echo.common.audio import TARGET_SR
from echo.data.schema import Segment
from echo.gen.config import AcousticsConfig

SILENCE_THRESHOLD = 0.02
TARGET_RMS = 0.08


@dataclass
class TurnAudio:
    speaker: str
    lang: str
    text: str
    emotion: str | None
    audio: np.ndarray
    bona_fide: bool
    generator: str | None


def trim_silence(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    active = np.flatnonzero(np.abs(audio) > SILENCE_THRESHOLD * peak)
    pad = int(0.01 * sr)
    first = max(0, int(active[0]) - pad)
    last = min(len(audio), int(active[-1]) + pad)
    return audio[first:last]


def prepare_turn(audio: np.ndarray, rng: np.random.Generator, sr: int) -> np.ndarray:
    trimmed = trim_silence(audio, sr)
    fade = int(rng.uniform(0.005, 0.03) * sr)
    fade = min(fade, len(trimmed) // 2)
    out = trimmed.copy()
    if fade > 0:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    level = float(np.sqrt(np.mean(np.square(out)))) or 1.0
    gain = TARGET_RMS * rng.uniform(0.7, 1.3) / level
    return (out * gain).astype(np.float32)


def assemble(
    turns: list[TurnAudio],
    config: AcousticsConfig,
    rng: np.random.Generator,
    sr: int = TARGET_SR,
) -> tuple[np.ndarray, list[Segment]]:
    placed: list[tuple[int, np.ndarray, TurnAudio]] = []
    cursor = 0
    previous_start = 0
    for index, turn in enumerate(turns):
        audio = prepare_turn(turn.audio, rng, sr)
        start = cursor + int(rng.uniform(*config.gap_s) * sr)
        overlaps = index > 0 and rng.random() < config.overlap_prob
        if overlaps and turns[index - 1].speaker != turn.speaker:
            back = int(rng.uniform(*config.overlap_s) * sr)
            previous_len = cursor - previous_start
            start = cursor - min(back, previous_len // 2)
        placed.append((start, audio, turn))
        previous_start = start
        cursor = max(cursor, start + len(audio))
    total = cursor + int(0.3 * sr)
    mix = np.zeros(total, dtype=np.float32)
    segments = []
    for start, audio, turn in placed:
        mix[start : start + len(audio)] += audio
        segments.append(
            Segment(
                start=start / sr,
                end=(start + len(audio)) / sr,
                speaker=turn.speaker,
                lang=turn.lang,
                text=turn.text,
                emotion=turn.emotion,
                bona_fide=turn.bona_fide,
                generator=turn.generator,
            )
        )
    return mix, segments
