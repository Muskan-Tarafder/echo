from dataclasses import dataclass

import numpy as np

from echo.anomaly.features import FEATURE_SCALE, feature_vector
from echo.anomaly.fusion import LogisticFusion

MIN_SIDE_S = 0.4
FALLBACK_DIVISOR = 10.0


@dataclass
class Seam:
    time: float
    features: np.ndarray
    score: float


def seam_times(segments: list[tuple[float, float]]) -> list[float]:
    ordered = sorted(segments)
    return [
        (end + start) / 2
        for (_, end), (start, _) in zip(ordered, ordered[1:], strict=False)
    ]


def seam_features(
    audio: np.ndarray, sr: int, time: float, context_s: float = 2.0
) -> np.ndarray | None:
    total = len(audio) / sr
    left = audio[int(max(0.0, time - context_s) * sr) : int(time * sr)]
    right = audio[int(time * sr) : int(min(total, time + context_s) * sr)]
    if min(len(left), len(right)) < MIN_SIDE_S * sr:
        return None
    gap = feature_vector(left, sr) - feature_vector(right, sr)
    return np.abs(gap) / FEATURE_SCALE


def score_seams(
    audio: np.ndarray,
    sr: int,
    times: list[float],
    fusion: LogisticFusion | None = None,
) -> list[Seam]:
    seams = []
    for time in times:
        features = seam_features(audio, sr, time)
        if features is None:
            continue
        if fusion is not None:
            score = float(fusion.predict(features)[0])
        else:
            score = float(min(1.0, np.linalg.norm(features) / FALLBACK_DIVISOR))
        seams.append(Seam(time, features, score))
    return seams


def flag_seams(seams: list[Seam], threshold: float) -> list[Seam]:
    return [seam for seam in seams if seam.score >= threshold]


def splice_span(flagged: list[Seam], pad_s: float = 0.5) -> tuple[float, float]:
    times = sorted(seam.time for seam in flagged)
    if len(times) >= 2:
        return times[0], times[-1]
    return max(0.0, times[0] - pad_s), times[0] + pad_s
