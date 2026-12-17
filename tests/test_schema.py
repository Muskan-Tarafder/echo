import pytest
from pydantic import ValidationError

from echo.data.schema import Clip, Segment, read_manifest, write_manifest


def make_clip(**overrides) -> Clip:
    base = dict(id="a", path="a.wav", source="t", split="train", duration=5.0)
    return Clip(**{**base, **overrides})


def test_generated_segment_cannot_be_bona_fide():
    with pytest.raises(ValidationError):
        Segment(start=0, end=1, bona_fide=True, generator="xtts_v2")


def test_segment_needs_positive_length():
    with pytest.raises(ValidationError):
        Segment(start=2, end=2)


def test_span_past_clip_end_is_rejected():
    with pytest.raises(ValidationError):
        make_clip(segments=[Segment(start=0, end=9)])


def test_manifest_round_trip(tmp_path):
    clip = make_clip(segments=[Segment(start=0, end=1, text="hi")])
    path = tmp_path / "m.jsonl"
    assert write_manifest(path, [clip]) == 1
    assert list(read_manifest(path)) == [clip]
