import csv
from collections.abc import Iterator
from pathlib import Path

from echo.common.audio import audio_duration
from echo.data.convert.base import relative_path, split_for
from echo.data.schema import Clip, Segment


def convert(
    root: Path, data_root: Path = Path("."), lang: str = "hi"
) -> Iterator[Clip]:
    with open(root / "validated.tsv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            path = root / "clips" / row["path"]
            if not path.exists():
                continue
            duration = audio_duration(path)
            segment = Segment(
                start=0.0,
                end=duration,
                speaker=f"cv_{row['client_id'][:16]}",
                lang=lang,
                text=row["sentence"],
                bona_fide=True,
            )
            yield Clip(
                id=f"cv_{lang}_{Path(row['path']).stem}",
                path=relative_path(path, data_root),
                source=f"common_voice_{lang}",
                split=split_for(row["client_id"]),
                duration=duration,
                languages=[lang],
                segments=[segment],
            )
