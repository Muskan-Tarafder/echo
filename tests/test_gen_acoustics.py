import numpy as np
import pytest

from echo.gen.acoustics import (
    add_noise_floor,
    apply_codec,
    apply_room,
    has_encoder,
    mix_background,
    rms,
)
from echo.gen.assemble import TurnAudio, assemble, trim_silence
from echo.gen.config import load_acoustics

SR = 16000


def tone(seconds: float, freq: float = 200.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_turn(speaker: str, seconds: float) -> TurnAudio:
    padded = np.concatenate([np.zeros(8000), tone(seconds), np.zeros(8000)])
    return TurnAudio(
        speaker, "en", "x", "neutral", padded.astype(np.float32), True, None
    )


def test_background_mixes_at_requested_snr():
    speech = tone(3.0)
    noise = np.random.default_rng(0).normal(0, 0.1, SR).astype(np.float32)
    mixed = mix_background(speech, noise, 0, len(speech), snr_db=10.0)
    residual = mixed - speech
    ratio = 20 * np.log10(rms(speech) / rms(residual))
    assert abs(ratio - 10.0) < 0.5


def test_background_only_touches_its_span():
    speech = np.zeros(SR * 4, dtype=np.float32) + 0.1
    noise = np.ones(100, dtype=np.float32)
    mixed = mix_background(speech, noise, SR, 2 * SR, snr_db=5.0)
    assert np.allclose(mixed[:SR], speech[:SR])
    assert not np.allclose(mixed[SR : 2 * SR], speech[SR : 2 * SR])


def test_room_keeps_length_and_level():
    audio = tone(2.0)
    wet = apply_room(audio, 0.6, np.random.default_rng(0))
    assert len(wet) == len(audio)
    assert abs(rms(wet) - rms(audio)) < 1e-3
    assert not np.allclose(wet, audio)


def test_dry_room_is_unchanged():
    audio = tone(1.0)
    assert apply_room(audio, 0.05, np.random.default_rng(0)) is audio


@pytest.mark.parametrize(
    "name", ["none", "amr_nb", "gsm", "opus_low", "mp3_low", "radio_bandpass"]
)
def test_every_codec_returns_same_length_audio(name):
    audio = tone(2.0, 500.0)
    out, impl = apply_codec(audio, name)
    assert len(out) == len(audio)
    assert impl in {"none", "scipy", "ffmpeg", "emulated"}
    if name == "none":
        assert out is audio


def test_codec_actually_changes_audio():
    audio = tone(2.0, 500.0)
    out, _ = apply_codec(audio, "mp3_low")
    assert not np.allclose(out, audio)


def test_missing_encoder_is_emulated_not_crashed():
    out, impl = apply_codec(tone(1.0), "amr_nb")
    expected = "ffmpeg" if has_encoder("libopencore_amrnb") else "emulated"
    assert impl == expected


def test_noise_floor_raises_quiet_parts():
    quiet = np.zeros(SR, dtype=np.float32)
    quiet[:100] = 0.5
    noisy = add_noise_floor(quiet, 30.0, np.random.default_rng(0))
    assert np.abs(noisy[SR // 2 :]).max() > 0


def test_trim_silence_removes_padding():
    padded = make_turn("a", 1.0).audio
    assert len(trim_silence(padded)) < len(padded) - 12000


def test_segments_match_audio_within_100ms():
    config = load_acoustics()
    rng = np.random.default_rng(1)
    turns = [make_turn(f"s{i % 2}", 1.0 + 0.3 * i) for i in range(6)]
    mix, segments = assemble(turns, config, rng)
    for seg in segments:
        a, b = int(seg.start * SR), int(seg.end * SR)
        assert np.abs(mix[a + 800 : b - 800]).max() > 0.01
        before = np.abs(mix[max(0, a - 1600) : max(0, a - 1600) + 800])
        gap_is_quiet = before.max() < 0.01 if a > 3200 else True
        overlapped = any(o is not seg and o.start < seg.start < o.end for o in segments)
        assert gap_is_quiet or overlapped


def test_assembly_is_reproducible():
    config = load_acoustics()
    turns = [make_turn("a", 1.0), make_turn("b", 1.2)]
    first = assemble(turns, config, np.random.default_rng(5))
    second = assemble(turns, config, np.random.default_rng(5))
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_overlap_happens_when_forced():
    config = load_acoustics().model_copy(update={"overlap_prob": 1.0})
    turns = [make_turn("a", 2.0), make_turn("b", 2.0)]
    _, segments = assemble(turns, config, np.random.default_rng(0))
    assert segments[1].start < segments[0].end
