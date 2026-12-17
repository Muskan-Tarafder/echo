import numpy as np

from echo.data.loader import MultiTaskLoader, clip_has_task, window_labels
from echo.data.schema import Clip, Event, Segment, write_manifest


def speech_clip(path: str) -> Clip:
    segments = [
        Segment(
            start=0,
            end=3,
            speaker="s1",
            lang="hi",
            text="namaste",
            emotion="happy",
            bona_fide=True,
        ),
        Segment(
            start=3,
            end=6,
            speaker="s2",
            lang="en",
            text="hello",
            bona_fide=False,
            generator="xtts_v2",
        ),
    ]
    return Clip(
        id="speech",
        path=path,
        source="t",
        split="train",
        duration=6.0,
        segments=segments,
    )


def event_clip(path: str) -> Clip:
    return Clip(
        id="env",
        path=path,
        source="t",
        split="train",
        duration=6.0,
        events=[Event(start=0, end=6, label="rain")],
    )


def test_event_only_clip_has_no_speech_tasks():
    clip = event_clip("x.wav")
    assert clip_has_task(clip, "events")
    assert not clip_has_task(clip, "asr")
    assert not clip_has_task(clip, "spoof")


def test_window_labels_set_masks_from_available_labels():
    labels, mask = window_labels(speech_clip("x.wav"), 0.0, 3.0)
    assert labels["asr"] == "namaste"
    assert labels["spoof"] == 0
    assert mask["events"] is False
    assert mask["asr"] and mask["lid"] and mask["diar"] and mask["emotion"]


def test_cut_transcript_is_not_labeled_for_asr():
    _, mask = window_labels(speech_clip("x.wav"), 1.0, 4.0)
    assert mask["asr"] is False
    assert mask["spoof"] is True


def test_window_with_generated_speech_is_spoof():
    labels, _ = window_labels(speech_clip("x.wav"), 3.5, 5.5)
    assert labels["spoof"] == 1


def test_mixed_task_batches_have_correct_masks(tmp_path, make_wav):
    speech = make_wav("speech")
    env = make_wav("env")
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [speech_clip(str(speech)), event_clip(str(env))])
    loader = MultiTaskLoader(
        [manifest], {"asr": 1.0, "events": 1.0}, crop_s=3.0, seed=1
    )
    batch = next(loader.batches(16, 1))
    assert batch["audio"].shape == (16, 48000)
    for row, clip_id in enumerate(batch["clip_ids"]):
        if clip_id == "env":
            assert not batch["mask"]["asr"][row]
            assert batch["mask"]["events"][row]
        else:
            assert batch["mask"]["asr"][row]
            assert not batch["mask"]["events"][row]
    assert set(batch["clip_ids"]) == {"speech", "env"}
    assert np.isfinite(batch["audio"]).all()


def test_loader_is_reproducible(tmp_path, make_wav):
    speech = make_wav("speech")
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [speech_clip(str(speech))])
    first = MultiTaskLoader([manifest], {"asr": 1.0}, crop_s=2.0, seed=4).sample()
    second = MultiTaskLoader([manifest], {"asr": 1.0}, crop_s=2.0, seed=4).sample()
    assert np.array_equal(first.audio, second.audio)
