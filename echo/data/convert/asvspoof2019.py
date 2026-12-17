from collections.abc import Iterator
from pathlib import Path

from echo.common.audio import audio_duration
from echo.data.convert.base import relative_path
from echo.data.schema import Clip, Segment

PARTS = {"train": "train", "dev": "val", "eval": "test"}


def convert(root: Path, data_root: Path = Path(".")) -> Iterator[Clip]:
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    for part, split in PARTS.items():
        protocol = protocols / f"ASVspoof2019.LA.cm.{part}.trl.txt"
        with open(protocol, encoding="utf-8") as handle:
            for line in handle:
                speaker, utt, _, attack, key = line.split()
                path = root / f"ASVspoof2019_LA_{part}" / "flac" / f"{utt}.flac"
                if not path.exists():
                    continue
                yield _clip(path, data_root, speaker, utt, attack, key, split)


def _clip(
    path: Path,
    data_root: Path,
    speaker: str,
    utt: str,
    attack: str,
    key: str,
    split: str,
) -> Clip:
    duration = audio_duration(path)
    bona_fide = key == "bonafide"
    segment = Segment(
        start=0.0,
        end=duration,
        speaker=speaker,
        lang="en",
        bona_fide=bona_fide,
        generator=None if bona_fide else attack,
    )
    return Clip(
        id=f"asv19_{utt}",
        path=relative_path(path, data_root),
        source="asvspoof2019_la",
        split=split,
        duration=duration,
        languages=["en"],
        segments=[segment],
    )
