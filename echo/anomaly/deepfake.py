import numpy as np

from echo.anomaly.features import feature_distance, feature_vector
from echo.anomaly.types import Candidate
from echo.scene.schema import Scene

NEIGHBOURS = 2


def channel_jumps(scene: Scene, audio: np.ndarray, sr: int) -> list[float]:
    vectors = []
    for segment in scene.segments:
        piece = audio[int(segment.t[0] * sr) : int(segment.t[1] * sr)]
        vectors.append(feature_vector(piece, sr) if len(piece) > 0.3 * sr else None)
    jumps = []
    for index, vector in enumerate(vectors):
        near = [
            v
            for j, v in enumerate(vectors)
            if v is not None and j != index and abs(j - index) <= NEIGHBOURS
        ]
        if vector is None or not near:
            jumps.append(0.0)
        else:
            jumps.append(feature_distance(vector, np.mean(near, axis=0)))
    return jumps


def deepfake_candidates(
    scene: Scene, audio: np.ndarray, sr: int, min_spoof: float = 0.05
) -> list[Candidate]:
    jumps = channel_jumps(scene, audio, sr)
    found = []
    for index, segment in enumerate(scene.segments):
        if segment.spoof_score is None or segment.spoof_score < min_spoof:
            continue
        signals = {"spoof_score": segment.spoof_score, "codec_jump": jumps[index]}
        found.append(Candidate("deepfake", segment.t, [index], signals))
    return found
