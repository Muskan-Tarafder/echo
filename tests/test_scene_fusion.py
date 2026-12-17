import numpy as np
import pytest

from echo.scene.fusion import (
    OnlineSpeakerClusterer,
    Vocab,
    build_scene,
    cosine,
    median_smooth,
    merge_words,
)
from echo.scene.stream import WindowOutput, Word, merge_frames, run_windows

SR = 16000
FPS = 10.0
VOCAB = Vocab(
    langs=["hi", "en"], emotions=["neutral", "angry"], events=["rain", "horn"]
)


def window(
    start, duration=4.0, lid=0, emotion=0, event=None, spoof=0.1, emb=None, words=()
):
    frames = int(duration * FPS)
    lid_frames = np.zeros((frames, 2))
    lid_frames[:, lid] = 1
    emo = np.zeros((frames, 2))
    emo[:, emotion] = 1
    ev = np.zeros((frames, 2))
    if event is not None:
        ev[:, event] = 0.9
    return WindowOutput(
        start=start,
        duration=duration,
        fps=FPS,
        frames={"lid": lid_frames, "emotion": emo, "events": ev},
        spoof=spoof,
        embedding=emb,
        words=list(words),
    )


class FakeModel:
    def predict(self, audio, sr):
        return window(0.0, len(audio) / sr)


def test_run_windows_uses_four_second_windows_with_one_second_overlap():
    outputs = run_windows(np.zeros(SR * 10, dtype=np.float32), SR, FakeModel())
    assert [o.start for o in outputs] == [0.0, 3.0, 6.0]
    assert outputs[-1].duration == 4.0


def test_run_windows_shifts_word_times_to_the_clip_clock():
    class Talker:
        def predict(self, audio, sr):
            out = window(0.0, len(audio) / sr)
            out.words = [Word(0.5, 1.0, "hi")]
            return out

    outputs = run_windows(np.zeros(SR * 7, dtype=np.float32), SR, Talker())
    assert outputs[1].words[0].start == pytest.approx(3.5)


def test_overlap_frames_are_averaged():
    first = window(0.0, 4.0, lid=0)
    second = window(3.0, 4.0, lid=1)
    merged, fps = merge_frames([first, second], "lid")
    assert merged[5].tolist() == [1.0, 0.0]
    assert merged[35].tolist() == [0.5, 0.5]
    assert merged[60].tolist() == [0.0, 1.0]


def test_overlapping_words_are_not_duplicated():
    shared = Word(3.4, 3.8, "kal")
    first = window(0.0, words=[Word(0.5, 1.0, "aaj"), shared])
    second = window(3.0, words=[Word(3.4, 3.8, "kal"), Word(5.0, 5.5, "milte")])
    texts = [w.text for w in merge_words([first, second])]
    assert texts == ["aaj", "kal", "milte"]


def test_speaker_ids_stay_stable_over_a_long_stream():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 1, (3, 32))
    clusterer = OnlineSpeakerClusterer(threshold=0.6)
    swaps = 0
    for turn in range(300):
        who = int(rng.integers(3))
        embedding = centers[who] + rng.normal(0, 0.3, 32)
        label, _ = clusterer.assign(embedding)
        if turn >= 20 and label != f"S{_first_label(clusterer, centers, who)}":
            swaps += 1
    assert len(clusterer.centroids) == 3
    assert swaps / 280 < 0.02


def _first_label(clusterer, centers, who):
    sims = [cosine(centers[who], c) for c in clusterer.centroids]
    return int(np.argmax(sims)) + 1


def test_median_smooth_removes_a_single_glitch():
    assert median_smooth(["a", "a", "b", "a", "a"], 3) == ["a"] * 5
    assert median_smooth([], 3) == []


def test_build_scene_reads_language_emotion_events_speaker_and_spoof():
    emb = np.ones(8)
    outputs = [
        window(
            0.0,
            lid=0,
            emotion=1,
            event=1,
            spoof=0.2,
            emb=emb,
            words=[Word(0.5, 1.0, "namaste")],
        ),
        window(
            3.0, lid=1, emotion=0, spoof=0.9, emb=-emb, words=[Word(5.0, 5.5, "hello")]
        ),
    ]
    scene = build_scene("c1", outputs, [(0.2, 2.5), (4.5, 6.5)], VOCAB)
    first, second = scene.segments
    assert (first.lang, first.emotion, first.events) == ("hi", "angry", ["horn"])
    assert first.text == "namaste" and second.text == "hello"
    assert first.speaker == "S1" and second.speaker == "S2"
    assert second.lang == "en" and second.spoof_score == 0.9


def test_build_scene_with_no_windows_is_empty_but_valid():
    assert build_scene("x", [], [(0, 1)], VOCAB).segments == []
