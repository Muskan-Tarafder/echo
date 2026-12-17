import numpy as np


def det_points(scores: list[float], labels: list[int]):
    values = np.asarray(scores, dtype=float)
    truth = np.asarray(labels, dtype=int)
    spoof, real = values[truth == 1], values[truth == 0]
    if spoof.size == 0 or real.size == 0:
        raise ValueError("EER needs both spoof and bona fide examples")
    thresholds = np.unique(values)
    miss = np.array([(spoof < t).mean() for t in thresholds])
    false_alarm = np.array([(real >= t).mean() for t in thresholds])
    return thresholds, miss, false_alarm


def eer(scores: list[float], labels: list[int]) -> tuple[float, float]:
    thresholds, miss, false_alarm = det_points(scores, labels)
    index = int(np.argmin(np.abs(miss - false_alarm)))
    return float((miss[index] + false_alarm[index]) / 2), float(thresholds[index])
