from dataclasses import dataclass


@dataclass
class Candidate:
    type: str
    t: tuple[float, float]
    segments: list[int]
    signals: dict[str, float]
