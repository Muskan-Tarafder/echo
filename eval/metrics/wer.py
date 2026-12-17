import unicodedata


def normalize(text: str) -> list[str]:
    kept = [
        c if unicodedata.category(c)[0] in "LMN" or c.isspace() else " "
        for c in text.lower()
    ]
    return "".join(kept).split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i]
        for j, h in enumerate(hyp, start=1):
            cost = 0 if r == h else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        previous = current
    return previous[-1]


def error_rate(refs: list[str], hyps: list[str], unit: str = "word") -> float:
    errors, total = 0, 0
    for ref, hyp in zip(refs, hyps, strict=True):
        if unit == "word":
            ref_units, hyp_units = normalize(ref), normalize(hyp)
        else:
            ref_units = list("".join(normalize(ref)))
            hyp_units = list("".join(normalize(hyp)))
        errors += edit_distance(ref_units, hyp_units)
        total += len(ref_units)
    return errors / total if total else 0.0


def wer(refs: list[str], hyps: list[str]) -> float:
    return error_rate(refs, hyps, "word")


def cer(refs: list[str], hyps: list[str]) -> float:
    return error_rate(refs, hyps, "char")
