from collections import Counter, defaultdict


def confusion(refs: list[str], preds: list[str]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter] = defaultdict(Counter)
    for ref, pred in zip(refs, preds, strict=True):
        table[ref][pred] += 1
    return {ref: dict(counts) for ref, counts in table.items()}


def weighted_accuracy(refs: list[str], preds: list[str]) -> float:
    if not refs:
        return 0.0
    return sum(r == p for r, p in zip(refs, preds, strict=True)) / len(refs)


def unweighted_accuracy(refs: list[str], preds: list[str]) -> float:
    table = confusion(refs, preds)
    if not table:
        return 0.0
    recalls = [
        counts.get(ref, 0) / sum(counts.values()) for ref, counts in table.items()
    ]
    return sum(recalls) / len(recalls)
