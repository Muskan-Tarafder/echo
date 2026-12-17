import numpy as np
from scipy.optimize import linear_sum_assignment

FRAME_S = 0.01


def _matrix(turns: list[tuple[float, float, str]], frames: int):
    names = sorted({speaker for _, _, speaker in turns})
    grid = np.zeros((len(names), frames), dtype=np.int32)
    for start, end, speaker in turns:
        row = names.index(speaker)
        grid[row, int(start / FRAME_S) : int(end / FRAME_S)] = 1
    return grid


def der(
    reference: list[tuple[float, float, str]],
    hypothesis: list[tuple[float, float, str]],
) -> float:
    if not reference:
        return 0.0
    horizon = max(end for _, end, _ in reference + hypothesis)
    frames = int(horizon / FRAME_S) + 1
    ref = _matrix(reference, frames)
    hyp = _matrix(hypothesis, frames) if hypothesis else np.zeros((0, frames), int)
    correct = np.zeros(frames, dtype=np.int32)
    if hyp.shape[0]:
        rows, cols = linear_sum_assignment(-(ref @ hyp.T))
        for r, c in zip(rows, cols, strict=True):
            correct += ref[r] * hyp[c]
    n_ref, n_hyp = ref.sum(axis=0), hyp.sum(axis=0)
    miss = np.maximum(n_ref - n_hyp, 0)
    false_alarm = np.maximum(n_hyp - n_ref, 0)
    confusion = np.minimum(n_ref, n_hyp) - correct
    return float((miss + false_alarm + confusion).sum() / n_ref.sum())
