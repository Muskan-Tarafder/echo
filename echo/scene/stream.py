from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from echo.common.audio import chunk


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class WindowOutput:
    start: float
    duration: float
    fps: float
    frames: dict[str, np.ndarray] = field(default_factory=dict)
    spoof: float | None = None
    embedding: np.ndarray | None = None
    words: list[Word] = field(default_factory=list)


class WindowModel(Protocol):
    def predict(self, audio: np.ndarray, sr: int) -> WindowOutput: ...


def run_windows(
    audio: np.ndarray,
    sr: int,
    model: WindowModel,
    window_s: float = 4.0,
    overlap_s: float = 1.0,
) -> list[WindowOutput]:
    outputs = []
    for start, piece in chunk(audio, sr, window_s, overlap_s):
        result = model.predict(piece, sr)
        result.start = start
        result.duration = len(piece) / sr
        result.words = [
            Word(w.start + start, w.end + start, w.text) for w in result.words
        ]
        outputs.append(result)
    return outputs


def merge_frames(outputs: list[WindowOutput], key: str) -> tuple[np.ndarray, float]:
    fps = outputs[0].fps
    total = max(o.start + o.duration for o in outputs)
    classes = outputs[0].frames[key].shape[1]
    length = int(np.ceil(total * fps)) + 1
    summed = np.zeros((length, classes))
    counts = np.zeros(length)
    for output in outputs:
        frames = output.frames[key]
        first = int(round(output.start * fps))
        last = min(first + len(frames), length)
        summed[first:last] += frames[: last - first]
        counts[first:last] += 1
    counts[counts == 0] = 1
    return summed / counts[:, None], fps
