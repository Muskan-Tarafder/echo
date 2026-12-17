from echo.anomaly.types import Candidate
from echo.scene.schema import Scene

MAX_SIM = 0.98


def speaker_candidates(scene: Scene) -> list[Candidate]:
    seen: set[str] = set()
    found = []
    for index, segment in enumerate(scene.segments):
        if segment.speaker is None or segment.speaker_sim is None:
            continue
        returning = segment.speaker in seen
        seen.add(segment.speaker)
        if not returning or segment.speaker_sim >= MAX_SIM:
            continue
        signals = {"drift": 1.0 - segment.speaker_sim}
        found.append(Candidate("speaker_inconsistency", segment.t, [index], signals))
    return found
