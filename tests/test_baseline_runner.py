import json

import numpy as np
import pytest
import soundfile as sf

from echo.baseline.components import AsrResult, Components
from echo.baseline.config import load_baseline
from echo.baseline.pipeline import BaselinePipeline
from echo.data.schema import Attack, Clip, Event, Segment, write_manifest
from echo.gen.config import load_settings
from echo.scene.schema import Alert, Evidence, Scene, SceneSegment
from eval.report.baseline_metrics import compute_metrics, lang_group
from eval.runners.baseline import run_baseline

SR = 16000


def make_clip(cid, source="cv", **kw) -> Clip:
    base = dict(id=cid, path=f"{cid}.wav", source=source, split="test", duration=6.0)
    return Clip(**{**base, **kw})


def scene(cid, segments, alerts=(), latency=300.0):
    return Scene(
        clip_id=cid, segments=segments, alerts=list(alerts), latency_ms=latency
    )


def seg(start, end, **kw):
    return SceneSegment(t=(start, end), **kw)


def test_asr_is_grouped_by_domain_and_code_switch():
    clips = [
        make_clip("a", segments=[Segment(start=0, end=3, lang="hi", text="ek do")]),
        make_clip(
            "b",
            "generated",
            segments=[Segment(start=0, end=3, lang="hi-en", text="ek two")],
        ),
    ]
    scenes = {
        "a": scene("a", [seg(0, 3, text="ek do")]),
        "b": scene("b", [seg(0, 3, text="ek too")]),
    }
    asr = compute_metrics(clips, scenes)["asr"]
    assert asr["public/hi"]["wer"] == 0.0
    assert asr["generated/code_switch"]["wer"] == 0.5


def test_lid_component_credit_for_code_switch():
    clip = make_clip("a", segments=[Segment(start=0, end=3, lang="hi-en", text="x")])
    result = compute_metrics([clip], {"a": scene("a", [seg(0, 3, lang="hi")])})
    assert result["lid"]["public"]["exact"] == 0.0
    assert result["lid"]["public"]["component"] == 1.0


def test_spoof_eer_is_split_by_generator_set():
    segments = [
        Segment(start=0, end=2, bona_fide=True),
        Segment(start=2, end=4, bona_fide=False, generator="xtts_v2"),
    ]
    clip = make_clip(
        "g", "generated", segments=segments, meta={"generator_set": "seen"}
    )
    spoofed = scene("g", [seg(0, 2, spoof_score=0.1), seg(2, 4, spoof_score=0.9)])
    result = compute_metrics([clip], {"g": spoofed})["spoof"]
    assert result["generated"]["eer"] == 0.0
    assert result["generated/seen"]["n"] == 2


def test_anomaly_metrics_score_missed_splice_and_clean_false_alarm():
    spliced = make_clip(
        "s",
        "generated",
        segments=[Segment(start=0, end=2)],
        attacks=[Attack(type="splice", start=2.0, end=3.0)],
    )
    clean = make_clip("c", "generated", segments=[Segment(start=0, end=2)], attacks=[])
    alert = Alert(
        id="a1", type="deepfake", t=(0, 2), score=0.9, evidence=Evidence(segments=[0])
    )
    scenes = {
        "s": scene("s", [seg(0, 2)]),
        "c": scene("c", [seg(0, 2)], alerts=[alert]),
    }
    result = compute_metrics([spliced, clean], scenes)["anomalies"]
    assert result["splice"]["recall"] == 0.0 and result["splice"]["n_attacks"] == 1
    assert result["deepfake"]["false_alarm_rate_clean"] == 1.0


def test_events_and_emotion_and_latency():
    clip = make_clip(
        "e",
        segments=[
            Segment(start=0, end=3, emotion="happy"),
            Segment(start=3, end=5, emotion="fear"),
        ],
        events=[Event(start=0, end=6, label="rain")],
    )
    sc = scene(
        "e", [seg(0, 3, emotion="happy", events=["rain"]), seg(3, 5, emotion="sad")]
    )
    result = compute_metrics([clip], {"e": sc})
    assert result["emotion"]["public"]["n"] == 1
    assert result["events"]["public"]["f1"] == 1.0
    assert result["latency"]["rtf"] == pytest.approx(0.05)


def test_lang_group_prefers_code_switch():
    clip = make_clip("x", segments=[Segment(start=0, end=1, lang="ta-en")])
    assert lang_group(clip) == "code_switch"


def test_missing_scenes_are_skipped_not_crashed():
    assert compute_metrics([make_clip("z")], {})["clips_scored"] == 0


class Stub:
    def regions(self, audio, sr):
        return [(0.0, 2.0)]

    def transcribe(self, audio, sr):
        return AsrResult("ek do", "hi")

    def turns(self, audio, sr):
        return [(0.0, 2.0, "A")]

    def classify(self, audio, sr):
        return "neutral"

    def tag(self, audio, sr):
        return []

    def score(self, audio, sr):
        return 0.2


def test_runner_writes_scenes_results_and_resumes(tmp_path):
    sf.write(str(tmp_path / "k.wav"), np.zeros(SR * 3), SR)
    clip = make_clip(
        "k", duration=3.0, segments=[Segment(start=0, end=2, lang="hi", text="ek do")]
    )
    write_manifest(tmp_path / "m.jsonl", [clip])
    stub = Stub()
    parts = Components(stub, stub, stub, stub, stub, stub)
    pipeline = BaselinePipeline(parts, load_baseline(), load_settings())
    out = tmp_path / "out"
    result = run_baseline([str(tmp_path / "m.jsonl")], tmp_path, out, pipeline)
    assert result["metrics"]["asr"]["public/hi"]["wer"] == 0.0
    saved = json.loads((out / "baseline_results.json").read_text())
    assert saved["models"]["asr"] == "openai/whisper-small"
    assert (out / "scenes" / "k.json").exists()
    parts.asr = None
    again = run_baseline([str(tmp_path / "m.jsonl")], tmp_path, out, pipeline)
    assert again["metrics"]["clips_scored"] == 1
