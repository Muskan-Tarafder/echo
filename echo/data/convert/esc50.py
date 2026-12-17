import csv
from collections.abc import Iterator
from pathlib import Path

from echo.common.audio import audio_duration
from echo.data.convert.base import relative_path
from echo.data.events import esc50_to_event
from echo.data.schema import Clip, Event

FOLD_SPLIT = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}


def convert(root: Path, data_root: Path = Path(".")) -> Iterator[Clip]:
    mapping = esc50_to_event()
    with open(root / "meta" / "esc50.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = mapping.get(row["category"])
            if label is None:
                continue
            path = root / "audio" / row["filename"]
            duration = audio_duration(path)
            yield Clip(
                id=f"esc50_{Path(row['filename']).stem}",
                path=relative_path(path, data_root),
                source="esc50",
                split=FOLD_SPLIT[int(row["fold"])],
                duration=duration,
                events=[Event(start=0.0, end=duration, label=label)],
                meta={"category": row["category"]},
            )
