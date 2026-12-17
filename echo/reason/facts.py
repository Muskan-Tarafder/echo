import re

from echo.scene.schema import Scene

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def segment_line(index: int, segment) -> str:
    parts = [
        f"[{index}] {segment.t[0]:.2f}-{segment.t[1]:.2f}s",
        f"speaker={segment.speaker}",
        f"lang={segment.lang}",
        f"emotion={segment.emotion}",
        f"events={','.join(segment.events) or 'none'}",
        f"spoof={segment.spoof_score}",
        f'text="{segment.text}"',
    ]
    return " ".join(parts)


def scene_text(scene: Scene) -> str:
    lines = [segment_line(i, s) for i, s in enumerate(scene.segments)]
    for alert in scene.alerts:
        signals = ", ".join(f"{k}={v:.2f}" for k, v in alert.evidence.signals.items())
        lines.append(
            f"ALERT {alert.id} type={alert.type} t={alert.t[0]:.2f}-{alert.t[1]:.2f}s "
            f"score={alert.score:.2f} segments={alert.evidence.segments} {signals}"
        )
    return "\n".join(lines)


def allowed_numbers(scene: Scene) -> list[float]:
    values: list[float] = [float(i) for i in range(len(scene.segments) + 2)]
    values += [
        float(len(scene.alerts)),
        float(len({s.speaker for s in scene.segments})),
    ]
    for segment in scene.segments:
        values += [segment.t[0], segment.t[1], segment.t[1] - segment.t[0]]
        values += [
            v for v in (segment.spoof_score, segment.speaker_sim) if v is not None
        ]
    for alert in scene.alerts:
        values += [alert.t[0], alert.t[1], alert.t[1] - alert.t[0], alert.score]
        values += list(alert.evidence.signals.values())
    if scene.segments:
        values.append(max(s.t[1] for s in scene.segments))
    return values


def number_is_supported(raw: str, allowed: list[float]) -> bool:
    number = float(raw)
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    tolerance = 0.5 * 10**-decimals + 1e-9
    for value in allowed:
        if abs(number - value) <= tolerance:
            return True
        is_score = 0 < value <= 1
        if is_score and "." not in raw and abs(number - value * 100) <= 0.5 + 1e-9:
            return True
    return False
