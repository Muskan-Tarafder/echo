from collections.abc import Iterator
from pathlib import Path

from echo.common.audio import audio_duration
from echo.data.convert.base import relative_path, split_for
from echo.data.schema import Clip, Segment

EMOTIONS = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def convert(root: Path, data_root: Path = Path(".")) -> Iterator[Clip]:
    for path in sorted(root.glob("*.wav")):
        actor, _, code, _ = path.stem.split("_")
        duration = audio_duration(path)
        segment = Segment(
            start=0.0,
            end=duration,
            speaker=f"cremad_{actor}",
            lang="en",
            emotion=EMOTIONS[code],
            bona_fide=True,
        )
        yield Clip(
            id=f"cremad_{path.stem}",
            path=relative_path(path, data_root),
            source="crema_d",
            split=split_for(actor),
            duration=duration,
            languages=["en"],
            segments=[segment],
        )
