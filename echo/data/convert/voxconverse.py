from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from echo.common.audio import audio_duration
from echo.data.convert.base import relative_path
from echo.data.schema import Clip, Segment


def read_rttm(path: Path) -> dict[str, list[Segment]]:
    turns: dict[str, list[Segment]] = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if not fields or fields[0] != "SPEAKER":
                continue
            start = float(fields[3])
            turns[fields[1]].append(
                Segment(
                    start=start,
                    end=start + float(fields[4]),
                    speaker=f"vc_{fields[1]}_{fields[7]}",
                )
            )
    return turns


def convert(
    root: Path, data_root: Path = Path("."), part: str = "dev"
) -> Iterator[Clip]:
    split = "train" if part == "dev" else "test"
    turns = read_rttm_dir(root / "rttm")
    for path in sorted((root / part).glob("*.wav")):
        segments = turns.get(path.stem)
        if not segments:
            continue
        duration = audio_duration(path)
        yield Clip(
            id=f"vc_{path.stem}",
            path=relative_path(path, data_root),
            source="voxconverse",
            split=split,
            duration=duration,
            segments=sorted(segments, key=lambda s: s.start),
        )


def read_rttm_dir(directory: Path) -> dict[str, list[Segment]]:
    merged: dict[str, list[Segment]] = {}
    for rttm in sorted(directory.glob("*.rttm")):
        merged.update(read_rttm(rttm))
    return merged
