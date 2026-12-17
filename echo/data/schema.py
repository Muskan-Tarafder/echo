import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Segment(BaseModel):
    start: float
    end: float
    speaker: str | None = None
    lang: str | None = None
    text: str | None = None
    emotion: str | None = None
    bona_fide: bool | None = None
    generator: str | None = None

    @model_validator(mode="after")
    def check(self) -> "Segment":
        if self.end <= self.start:
            raise ValueError("segment end must be after start")
        if self.bona_fide and self.generator:
            raise ValueError("a generated segment can never be bona fide")
        return self


class Event(BaseModel):
    start: float
    end: float
    label: str

    @model_validator(mode="after")
    def check(self) -> "Event":
        if self.end <= self.start:
            raise ValueError("event end must be after start")
        return self


class Attack(BaseModel):
    type: Literal["clone", "splice", "env_mismatch", "replay"]
    start: float
    end: float
    target_speaker: str | None = None
    generator: str | None = None


class Clip(BaseModel):
    id: str
    path: str
    source: str
    split: Literal["train", "val", "test"]
    duration: float = Field(gt=0)
    sample_rate: int = 16000
    languages: list[str] = Field(default_factory=list)
    segments: list[Segment] | None = None
    events: list[Event] | None = None
    attacks: list[Attack] | None = None
    meta: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_spans(self) -> "Clip":
        spans = []
        for group in (self.segments, self.events, self.attacks):
            spans.extend(group or [])
        for item in spans:
            if item.end > self.duration + 0.05:
                raise ValueError(f"{self.id}: span ends after the clip does")
        return self


def write_manifest(path: str | Path, clips: Iterable[Clip]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(target, "w", encoding="utf-8") as handle:
        for clip in clips:
            handle.write(clip.model_dump_json() + "\n")
            count += 1
    return count


def read_manifest(path: str | Path) -> Iterator[Clip]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield Clip.model_validate(json.loads(line))
