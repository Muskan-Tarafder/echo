import numpy as np


def micro_prf(refs: list[set[str]], preds: list[set[str]]) -> dict[str, float]:
    tp = sum(len(r & p) for r, p in zip(refs, preds, strict=True))
    fp = sum(len(p - r) for r, p in zip(refs, preds, strict=True))
    fn = sum(len(r - p) for r, p in zip(refs, preds, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def average_precision(scores: list[float], labels: list[int]) -> float:
    order = np.argsort(-np.asarray(scores, dtype=float))
    truth = np.asarray(labels)[order]
    if truth.sum() == 0:
        return 0.0
    hits = np.cumsum(truth)
    precision = hits / np.arange(1, len(truth) + 1)
    return float((precision * truth).sum() / truth.sum())


def mean_average_precision(
    scores: dict[str, list[float]], labels: dict[str, list[int]]
) -> float:
    values = [average_precision(scores[k], labels[k]) for k in scores if sum(labels[k])]
    return float(np.mean(values)) if values else 0.0
