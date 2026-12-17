from dataclasses import dataclass

import numpy as np

from echo.scene.schema import Scene, SceneSegment
from echo.scene.stream import WindowOutput, Word, merge_frames


@dataclass
class Vocab:
    langs: list[str]
    emotions: list[str]
    events: list[str]
    event_threshold: float = 0.4


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else 0.0


class OnlineSpeakerClusterer:
    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold
        self.centroids: list[np.ndarray] = []
        self.counts: list[int] = []

    def assign(self, embedding: np.ndarray) -> tuple[str, float]:
        best, best_sim = -1, -1.0
        for index, centroid in enumerate(self.centroids):
            similarity = cosine(embedding, centroid)
            if similarity > best_sim:
                best, best_sim = index, similarity
        if best < 0 or best_sim < self.threshold:
            self.centroids.append(embedding.astype(float).copy())
            self.counts.append(1)
            return f"S{len(self.centroids)}", 1.0
        count = self.counts[best]
        self.centroids[best] = (self.centroids[best] * count + embedding) / (count + 1)
        self.counts[best] = count + 1
        return f"S{best + 1}", best_sim


def merge_words(outputs: list[WindowOutput]) -> list[Word]:
    kept: list[Word] = []
    for index, output in enumerate(outputs):
        end = output.start + output.duration
        low = (
            output.start if index == 0 else output.start + _half_overlap(outputs, index)
        )
        last = index == len(outputs) - 1
        high = end if last else end - _half_overlap(outputs, index + 1)
        for word in output.words:
            middle = (word.start + word.end) / 2
            if low <= middle < high or (last and middle >= low):
                kept.append(word)
    return sorted(kept, key=lambda w: w.start)


def _half_overlap(outputs: list[WindowOutput], index: int) -> float:
    previous = outputs[index - 1]
    shared = previous.start + previous.duration - outputs[index].start
    return max(0.0, shared) / 2


def median_smooth(labels: list, width: int) -> list:
    if width <= 1 or not labels:
        return list(labels)
    half = width // 2
    smoothed = []
    for index in range(len(labels)):
        part = labels[max(0, index - half) : index + half + 1]
        smoothed.append(max(set(part), key=part.count))
    return smoothed


def _frames_in(array: np.ndarray, fps: float, start: float, end: float):
    return array[int(start * fps) : max(int(end * fps), int(start * fps) + 1)]


def _overlapping(outputs: list[WindowOutput], start: float, end: float):
    return [o for o in outputs if o.start < end and o.start + o.duration > start]


def build_scene(
    clip_id: str,
    outputs: list[WindowOutput],
    regions: list[tuple[float, float]],
    vocab: Vocab,
    clusterer: OnlineSpeakerClusterer | None = None,
) -> Scene:
    if not outputs:
        return Scene(clip_id=clip_id)
    clusterer = clusterer or OnlineSpeakerClusterer()
    words = merge_words(outputs)
    lid, fps = merge_frames(outputs, "lid")
    emotion, _ = merge_frames(outputs, "emotion")
    events, _ = merge_frames(outputs, "events")
    segments = []
    for start, end in regions:
        near = _overlapping(outputs, start, end)
        text = " ".join(w.text for w in words if start <= (w.start + w.end) / 2 < end)
        speaker, similarity = None, None
        embeddings = [o.embedding for o in near if o.embedding is not None]
        if embeddings:
            speaker, similarity = clusterer.assign(np.mean(embeddings, axis=0))
        scores = [o.spoof for o in near if o.spoof is not None]
        lang = vocab.langs[int(_frames_in(lid, fps, start, end).mean(axis=0).argmax())]
        mood = vocab.emotions[
            int(_frames_in(emotion, fps, start, end).mean(axis=0).argmax())
        ]
        heard = _frames_in(events, fps, start, end).mean(axis=0)
        segments.append(
            SceneSegment(
                t=(start, end),
                speaker=speaker,
                lang=lang,
                text=text,
                emotion=mood,
                events=[
                    vocab.events[i]
                    for i in np.flatnonzero(heard >= vocab.event_threshold)
                ],
                spoof_score=float(max(scores)) if scores else None,
                speaker_sim=similarity,
            )
        )
    return Scene(clip_id=clip_id, segments=segments)
