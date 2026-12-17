from collections import defaultdict
from pathlib import Path

import numpy as np

from echo.common.audio import load_audio
from echo.data.schema import read_manifest

MAX_REAL_SECONDS = 12.0
MAX_EVENT_SECONDS = 10.0


class EventPool:
    def __init__(self, items: dict[str, list]) -> None:
        self.items = items

    @classmethod
    def from_manifests(cls, manifests: list[str | Path], data_root: str | Path):
        items: dict[str, list] = defaultdict(list)
        for manifest in manifests:
            for clip in read_manifest(manifest):
                for event in clip.events or []:
                    items[event.label].append(Path(data_root) / clip.path)
        return cls(dict(items))

    def labels(self) -> set[str]:
        return {label for label, values in self.items.items() if values}

    def sample(self, label: str, rng: np.random.Generator) -> np.ndarray:
        values = self.items[label]
        choice = values[int(rng.integers(len(values)))]
        if isinstance(choice, np.ndarray):
            return choice
        audio = load_audio(choice)
        return audio[: int(MAX_EVENT_SECONDS * 16000)]


class RealPool:
    def __init__(self, items: dict[tuple[str, str], dict[str, list]]) -> None:
        self.items = items

    @classmethod
    def from_manifests(cls, manifests: list[str | Path], data_root: str | Path):
        items: dict[tuple[str, str], dict[str, list]] = defaultdict(
            lambda: defaultdict(list)
        )
        for manifest in manifests:
            for clip in read_manifest(manifest):
                usable = clip.segments and len(clip.segments) == 1
                segment = clip.segments[0] if usable else None
                if not segment or not segment.text or segment.bona_fide is not True:
                    continue
                if clip.duration > MAX_REAL_SECONDS or not segment.speaker:
                    continue
                key = (clip.split, segment.lang or "")
                entry = (Path(data_root) / clip.path, segment.text)
                items[key][segment.speaker].append(entry)
        return cls({key: dict(value) for key, value in items.items()})

    def speakers(self, split: str, lang: str, minimum: int = 3) -> list[str]:
        pool = self.items.get((split, lang), {})
        return sorted(s for s, clips in pool.items() if len(clips) >= minimum)

    def sample(
        self, split: str, lang: str, speaker: str, rng: np.random.Generator
    ) -> tuple[np.ndarray, str]:
        clips = self.items[(split, lang)][speaker]
        choice = clips[int(rng.integers(len(clips)))]
        path, text = choice
        audio = path if isinstance(path, np.ndarray) else load_audio(path)
        return audio, text
