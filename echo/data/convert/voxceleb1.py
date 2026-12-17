from collections.abc import Iterator
from pathlib import Path

from echo.common.audio import audio_duration
from echo.data.convert.base import relative_path, split_for
from echo.data.schema import Clip, Segment


def convert(root: Path, data_root: Path = Path(".")) -> Iterator[Clip]:
    for path in sorted(root.glob("id*/*/*.wav")):
        speaker = path.parts[-3]
        duration = audio_duration(path)
        segment = Segment(
            start=0.0, end=duration, speaker=f"vox1_{speaker}", bona_fide=True
        )
        yield Clip(
            id=f"vox1_{speaker}_{path.parts[-2]}_{path.stem}",
            path=relative_path(path, data_root),
            source="voxceleb1",
            split=split_for(speaker),
            duration=duration,
            segments=[segment],
        )
