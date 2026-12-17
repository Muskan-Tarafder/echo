import numpy as np
import pytest

from echo.baseline.components import AsrResult, Components
from echo.baseline.config import load_baseline
from echo.baseline.pipeline import BaselinePipeline, claimed_setting, speaker_for
from echo.gen.config import load_settings

SR = 16000


class StubVAD:
    def __init__(self, regions):
        self.found = regions

    def regions(self, audio, sr):
        return self.found


class StubASR:
    def __init__(self, text="hello", lang="en"):
        self.result = AsrResult(text, lang)

    def transcribe(self, audio, sr):
        return self.result


class StubDiarizer:
    def turns(self, audio, sr):
        return [(0.0, 2.0, "A"), (2.0, 5.0, "B")]


class StubEmotion:
    def classify(self, audio, sr):
        return "neutral"


class StubEvents:
    def __init__(self, tags):
        self.tags = tags

    def tag(self, audio, sr):
        return self.tags


class StubSpoof:
    def __init__(self, scores):
        self.scores = list(scores)

    def score(self, audio, sr):
        return self.scores.pop(0)


def make_pipeline(regions, scores, text="hello", tags=()):
    parts = Components(
        vad=StubVAD(regions),
        asr=StubASR(text),
        diarizer=StubDiarizer(),
        emotion=StubEmotion(),
        events=StubEvents(list(tags)),
        spoof=StubSpoof(scores),
    )
    return BaselinePipeline(parts, load_baseline(), load_settings())


def audio(seconds=6.0):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_scene_has_one_segment_per_region_with_speakers():
    pipeline = make_pipeline([(0.0, 1.8), (2.2, 4.0)], [0.1, 0.2])
    scene = pipeline.run(audio(), SR, "c1")
    assert [s.speaker for s in scene.segments] == ["A", "B"]
    assert scene.latency_ms is not None and scene.clip_id == "c1"


def test_short_regions_are_dropped():
    pipeline = make_pipeline([(0.0, 0.1), (1.0, 2.0)], [0.1])
    assert len(pipeline.run(audio(), SR, "c").segments) == 1


def test_high_spoof_score_raises_deepfake_alert_citing_segment():
    pipeline = make_pipeline([(0.0, 1.5), (2.0, 3.5)], [0.1, 0.93])
    scene = pipeline.run(audio(), SR, "c")
    assert len(scene.alerts) == 1
    alert = scene.alerts[0]
    assert alert.type == "deepfake" and alert.evidence.segments == [1]
    assert alert.t == (2.0, 3.5)


def test_events_below_threshold_are_ignored():
    tags = [("traffic", 0.9), ("rain", 0.05)]
    scene = make_pipeline([(0.0, 2.0)], [0.1], tags=tags).run(audio(), SR, "c")
    assert scene.segments[0].events == ["traffic"]


def test_env_mismatch_when_speech_says_office_but_street_noise():
    tags = [("traffic", 0.8), ("horn", 0.7)]
    text = "the office meeting is about to start"
    scene = make_pipeline([(0.0, 2.0)], [0.1], text, tags).run(audio(), SR, "c")
    assert [a.type for a in scene.alerts] == ["env_mismatch"]
    assert "office" in scene.alerts[0].rationale


def test_no_env_alert_when_background_matches_claim():
    tags = [("keyboard", 0.8)]
    text = "office meeting"
    scene = make_pipeline([(0.0, 2.0)], [0.1], text, tags).run(audio(), SR, "c")
    assert scene.alerts == []


def test_baseline_never_reports_splice():
    scene = make_pipeline([(0.0, 2.0)], [0.99]).run(audio(), SR, "c")
    assert "splice" not in {a.type for a in scene.alerts}


def test_helpers():
    assert speaker_for((0.5, 1.0), [(0, 2, "A")]) == "A"
    assert speaker_for((9.0, 10.0), [(0, 2, "A")]) is None
    keywords = {"office": ["office"], "home": ["home"]}
    assert claimed_setting("nothing here", keywords) is None
    assert claimed_setting("at the OFFICE", keywords) == "office"


def test_scene_schema_rejects_alert_citing_missing_segment():
    from echo.scene.schema import Alert, Evidence, Scene

    alert = Alert(
        id="a1", type="deepfake", t=(0, 1), score=0.9, evidence=Evidence(segments=[3])
    )
    with pytest.raises(ValueError):
        Scene(clip_id="x", alerts=[alert])
