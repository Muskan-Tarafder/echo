import numpy as np

from echo.data.schema import Attack, Clip, Event, Segment
from echo.gen.acoustics import apply_codec, apply_room, rms

ATTACK_TYPES = ("clone", "splice", "env_mismatch", "replay")


def clone_attack(segment: Segment, target: str, generator: str) -> Attack:
    return Attack(
        type="clone",
        start=segment.start,
        end=segment.end,
        target_speaker=target,
        generator=generator,
    )


def env_attack(duration: float) -> Attack:
    return Attack(type="env_mismatch", start=0.0, end=duration)


def replay_segment(
    audio: np.ndarray, segment: Segment, rng: np.random.Generator, sr: int
) -> np.ndarray:
    start, end = int(segment.start * sr), int(segment.end * sr)
    part = audio[start:end]
    level = rms(part)
    part = apply_room(part, float(rng.uniform(0.6, 1.0)), rng, sr)
    part, _ = apply_codec(part, "mp3_low", sr)
    out = audio.copy()
    out[start:end] = part * (level / max(rms(part), 1e-8))
    return out


def replay_attack(segment: Segment) -> Attack:
    return Attack(
        type="replay",
        start=segment.start,
        end=segment.end,
        target_speaker=segment.speaker,
        generator="replay",
    )


def cut_points(segments: list[Segment]) -> list[float]:
    ends = sorted({s.end for s in segments})
    return [t for t in ends if not any(s.start < t < s.end for s in segments)]


def _shift_items(items, point: float, length: float):
    shifted = []
    for item in items:
        update = {}
        if item.start >= point:
            update["start"] = item.start + length
            update["end"] = item.end + length
        elif item.end > point:
            update["end"] = item.end + length
        shifted.append(item.model_copy(update=update))
    return shifted


def splice_attack(
    audio: np.ndarray,
    clip: Clip,
    donor_audio: np.ndarray,
    donor_clip: Clip,
    rng: np.random.Generator,
    sr: int,
) -> tuple[np.ndarray, Clip]:
    donor = donor_clip.segments[int(rng.integers(len(donor_clip.segments)))]
    piece = donor_audio[int(donor.start * sr) : int(donor.end * sr)]
    length = len(piece) / sr
    points = cut_points(clip.segments) or [clip.segments[-1].end]
    point = points[int(rng.integers(len(points)))]
    cut = min(int(point * sr), len(audio))
    out = np.concatenate([audio[:cut], piece, audio[cut:]])
    segments = _shift_items(clip.segments, point, length)
    inserted = donor.model_copy(
        update={"start": point, "end": point + length, "speaker": donor.speaker}
    )
    segments = sorted(segments + [inserted], key=lambda s: s.start)
    events = _shift_items(clip.events or [], point, length)
    attack = Attack(type="splice", start=point, end=point + length, generator=None)
    updated = clip.model_copy(
        update={
            "segments": segments,
            "events": [Event(**e.model_dump()) for e in events],
            "attacks": [attack],
            "duration": len(out) / sr,
        }
    )
    return out, updated
