Span = tuple[float, float]


def overlaps(a: Span, b: Span) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def span_prf(predicted: list[list[Span]], truth: list[list[Span]]) -> dict[str, float]:
    tp = fp = fn = 0
    for preds, refs in zip(predicted, truth, strict=True):
        tp += sum(any(overlaps(p, r) for r in refs) for p in preds)
        fp += sum(not any(overlaps(p, r) for r in refs) for p in preds)
        fn += sum(not any(overlaps(p, r) for p in preds) for r in refs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def boundary_errors(predicted: list[Span], truth: list[Span]) -> list[float]:
    errors = []
    for ref in truth:
        near = [p for p in predicted if overlaps(p, ref)]
        if near:
            errors.append(min(abs(p[0] - ref[0]) for p in near))
    return errors


def false_alarm_rate(predicted: list[list[Span]]) -> float:
    if not predicted:
        return 0.0
    return sum(1 for preds in predicted if preds) / len(predicted)
