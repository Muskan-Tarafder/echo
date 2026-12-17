from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from echo.common.audio import TARGET_SR, load_segment
from echo.data.schema import Clip, read_manifest

TASKS = ("asr", "lid", "diar", "speaker", "emotion", "events", "spoof")


@dataclass
class Sample:
    clip_id: str
    task: str
    audio: np.ndarray
    labels: dict
    mask: dict[str, bool]


def clip_has_task(clip: Clip, task: str) -> bool:
    segments = clip.segments or []
    if task == "events":
        return clip.events is not None
    if task == "asr":
        return any(s.text for s in segments)
    if task == "lid":
        return any(s.lang for s in segments)
    if task in ("diar", "speaker"):
        return any(s.speaker for s in segments)
    if task == "emotion":
        return any(s.emotion for s in segments)
    if task == "spoof":
        return any(s.bona_fide is not None for s in segments)
    return False


def _overlapping(clip: Clip, start: float, end: float) -> list:
    return [s for s in clip.segments or [] if s.end > start and s.start < end]


def _shift(item, start: float, end: float) -> tuple[float, float]:
    return max(item.start, start) - start, min(item.end, end) - start


def _dominant(items: list, start: float, end: float, field: str) -> str | None:
    weights: Counter = Counter()
    for item in items:
        value = getattr(item, field)
        if value:
            lo, hi = _shift(item, start, end)
            weights[value] += hi - lo
    return weights.most_common(1)[0][0] if weights else None


def window_labels(clip: Clip, start: float, end: float) -> tuple[dict, dict]:
    segs = _overlapping(clip, start, end)
    labels: dict = {}
    mask = {task: False for task in TASKS}

    texts = [s for s in segs if s.text]
    cut = any(s.start < start or s.end > end for s in texts)
    if texts and not cut:
        labels["asr"] = " ".join(s.text for s in texts)
        mask["asr"] = True

    langs = [s for s in segs if s.lang]
    if langs:
        labels["lid"] = [(*_shift(s, start, end), s.lang) for s in langs]
        mask["lid"] = True

    speakers = [s for s in segs if s.speaker]
    if speakers:
        labels["diar"] = [(*_shift(s, start, end), s.speaker) for s in speakers]
        labels["speaker"] = _dominant(speakers, start, end, "speaker")
        mask["diar"] = mask["speaker"] = True

    emotion = _dominant(segs, start, end, "emotion")
    if emotion:
        labels["emotion"] = emotion
        mask["emotion"] = True

    if clip.events is not None:
        events = [e for e in clip.events if e.end > start and e.start < end]
        labels["events"] = [(*_shift(e, start, end), e.label) for e in events]
        mask["events"] = True

    flags = [s.bona_fide for s in segs]
    if flags and all(f is not None for f in flags):
        labels["spoof"] = int(not all(flags))
        mask["spoof"] = True
    return labels, mask


class MultiTaskLoader:
    def __init__(
        self,
        manifests: list[str | Path],
        weights: dict[str, float],
        data_root: str | Path = ".",
        split: str = "train",
        crop_s: float = 4.0,
        seed: int = 0,
        sample_rate: int = TARGET_SR,
    ) -> None:
        self.data_root = Path(data_root)
        self.crop_s = crop_s
        self.sample_rate = sample_rate
        self.rng = np.random.default_rng(seed)
        clips = [c for m in manifests for c in read_manifest(m) if c.split == split]
        self.pools = {
            task: [c for c in clips if clip_has_task(c, task)] for task in weights
        }
        active = [t for t in weights if self.pools[t] and weights[t] > 0]
        if not active:
            raise ValueError("no clips available for any weighted task")
        total = sum(weights[t] for t in active)
        self.tasks = active
        self.probs = np.array([weights[t] / total for t in active])

    def _random_window(self, clip: Clip) -> tuple[float, float]:
        start = 0.0
        if clip.duration > self.crop_s:
            start = float(self.rng.uniform(0, clip.duration - self.crop_s))
        return start, min(clip.duration, start + self.crop_s)

    def _aligned_window(self, clip: Clip) -> tuple[float, float]:
        texts = [s for s in clip.segments or [] if s.text]
        first = texts[int(self.rng.integers(len(texts)))]
        if first.end - first.start > self.crop_s:
            return self._random_window(clip)
        limit = first.start + self.crop_s
        fits = [s.end for s in texts if s.start >= first.start and s.end <= limit]
        return first.start, max(fits)

    def sample(self) -> Sample:
        task = str(self.rng.choice(self.tasks, p=self.probs))
        pool = self.pools[task]
        clip = pool[int(self.rng.integers(len(pool)))]
        if task == "asr":
            start, end = self._aligned_window(clip)
        else:
            start, end = self._random_window(clip)
        audio = load_segment(
            self.data_root / clip.path, start, end - start, self.sample_rate
        )
        labels, mask = window_labels(clip, start, end)
        return Sample(clip.id, task, audio, labels, mask)

    def batches(self, batch_size: int, count: int) -> Iterator[dict]:
        for _ in range(count):
            yield collate([self.sample() for _ in range(batch_size)])


def collate(samples: list[Sample]) -> dict:
    lengths = np.array([len(s.audio) for s in samples])
    audio = np.zeros((len(samples), int(lengths.max())), dtype=np.float32)
    for row, sample in enumerate(samples):
        audio[row, : len(sample.audio)] = sample.audio
    mask = {t: np.array([s.mask[t] for s in samples]) for t in TASKS}
    return {
        "audio": audio,
        "lengths": lengths,
        "mask": mask,
        "labels": [s.labels for s in samples],
        "clip_ids": [s.clip_id for s in samples],
        "tasks": [s.task for s in samples],
    }
