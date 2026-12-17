import json

import numpy as np
import pytest

from echo.common.llm import LLMClient, LLMConfig, LLMError, ProviderConfig
from echo.reason import guard
from echo.reason.reasoner import Reasoner
from echo.reason.schemas import ExplainOut
from echo.reason.templates import explain_fallback, qa_fallback, summary_fallback
from echo.scene.schema import Alert, Evidence, Scene, SceneSegment


def make_scene() -> Scene:
    segments = [
        SceneSegment(
            t=(0.0, 3.5),
            speaker="S1",
            lang="hi",
            text="kal milte hain",
            emotion="neutral",
            events=["traffic"],
            spoof_score=0.05,
        ),
        SceneSegment(
            t=(4.0, 7.25),
            speaker="S2",
            lang="hi-en",
            text="ok done",
            emotion="stressed",
            events=["traffic", "siren"],
            spoof_score=0.91,
        ),
    ]
    alert = Alert(
        id="a1",
        type="deepfake",
        t=(4.0, 7.25),
        score=0.91,
        evidence=Evidence(
            segments=[1], signals={"spoof_score": 0.91, "codec_jump": 0.3}
        ),
    )
    return Scene(clip_id="c", segments=segments, alerts=[alert])


class Scripted:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, **params):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def good(text="Spoof score 0.91 on S2 between 4.00 and 7.25 seconds.", cites=(1,)):
    return json.dumps({"rationale": text, "cites": list(cites)})


def test_guard_accepts_grounded_text():
    scene = make_scene()
    text = "S2 spoke hi-en with a spoof score of 0.91 over traffic and siren."
    assert guard.check(text, [1], scene) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("S9 sounds fake", "speaker S9"),
        ("The speaker used Tamil", "language tamil"),
        ("There was a gunshot impulse nearby", "sound gunshot_impulse"),
        ("The score was 0.55", "number 0.55"),
        ("Speaker S1 in ta-en", "language ta-en"),
    ],
)
def test_guard_rejects_invented_facts(text, expected):
    problems = guard.check(text, [0], make_scene())
    assert any(expected in p for p in problems), problems


def test_guard_checks_citations():
    scene = make_scene()
    assert any("does not exist" in p for p in guard.check("fine", [5], scene))
    assert any("no segment" in p for p in guard.check("fine", [], scene))
    assert guard.check("fine", [], scene, required=False) == []


def test_good_reply_is_used_as_is():
    scene = make_scene()
    client = Scripted(good())
    result = Reasoner(client).explain(scene, scene.alerts[0])
    assert result.source == "llm" and result.rejections == []


def test_hallucination_is_retried_once_with_the_error_message():
    scene = make_scene()
    client = Scripted(good("S7 was cloned"), good())
    result = Reasoner(client).explain(scene, scene.alerts[0])
    assert result.source == "llm" and len(result.rejections) == 1
    assert "speaker S7" in client.calls[1][-1]["content"]


def test_two_bad_replies_fall_back_to_the_template():
    scene = make_scene()
    client = Scripted(good("S7 was cloned"), good("score 0.12"))
    result = Reasoner(client).explain(scene, scene.alerts[0])
    assert result.source == "fallback"
    assert guard.check(result.output.rationale, result.output.cites, scene) == []


def test_malformed_json_is_rejected_then_falls_back():
    result = Reasoner(Scripted("nope", "still nope")).summarize(make_scene())
    assert result.source == "fallback" and 3 <= len(result.output.lines) <= 5


def test_fenced_json_is_accepted():
    client = Scripted("```json\n" + good() + "\n```")
    scene = make_scene()
    assert Reasoner(client).explain(scene, scene.alerts[0]).source == "llm"


def test_unreachable_provider_uses_fallback():
    scene = make_scene()
    result = Reasoner(Scripted(LLMError("down"))).explain(scene, scene.alerts[0])
    assert result.source == "fallback"


def test_offline_mode_gives_valid_output_with_the_network_off(tmp_path):
    def dead(url, headers, payload, timeout):
        raise ConnectionError("network is off")

    config = LLMConfig(
        providers=[
            ProviderConfig(name="local", base_url="http://localhost:1", model="q")
        ],
        fallback_order=["local"],
        cache_dir=str(tmp_path),
        max_retries=0,
    )
    reasoner = Reasoner(LLMClient(config, dead, lambda s: None))
    scene = reasoner.explain_all(make_scene())
    assert scene.alerts[0].rationale
    assert reasoner.summarize(scene).output.lines
    assert reasoner.ask(scene, "who spoke?").output.answerable is False


def test_qa_can_decline_without_citations():
    reply = json.dumps(
        {"answer": "Not in the scene.", "cites": [], "answerable": False}
    )
    result = Reasoner(Scripted(reply)).ask(make_scene(), "what colour was the car?")
    assert result.source == "llm" and result.output.answerable is False


def test_answerable_qa_must_cite():
    reply = json.dumps({"answer": "S1 spoke hi.", "cites": [], "answerable": True})
    result = Reasoner(Scripted(reply, reply)).ask(make_scene(), "who spoke first?")
    assert result.source == "fallback"


def test_explain_all_fills_every_alert():
    scene = make_scene()
    result = Reasoner(Scripted(good())).explain_all(scene)
    assert "0.91" in result.alerts[0].rationale


def test_every_fallback_passes_the_guard_on_random_scenes():
    rng = np.random.default_rng(0)
    langs, events = ["hi", "en", "hi-en"], ["traffic", "rain", "crowd"]
    for _ in range(100):
        count = int(rng.integers(1, 6))
        segments = []
        cursor = 0.0
        for _ in range(count):
            length = float(rng.uniform(0.5, 4.0))
            segments.append(
                SceneSegment(
                    t=(round(cursor, 2), round(cursor + length, 2)),
                    speaker=f"S{int(rng.integers(1, 4))}",
                    lang=str(rng.choice(langs)),
                    events=[
                        str(e)
                        for e in rng.choice(
                            events, int(rng.integers(0, 3)), replace=False
                        )
                    ],
                    spoof_score=round(float(rng.uniform()), 2),
                )
            )
            cursor += length + 0.3
        alerts = []
        if rng.random() < 0.7:
            alerts.append(
                Alert(
                    id="a1",
                    type="deepfake",
                    t=segments[0].t,
                    score=round(float(rng.uniform()), 2),
                    evidence=Evidence(
                        segments=[0],
                        signals={"spoof_score": round(float(rng.uniform()), 2)},
                    ),
                )
            )
        scene = Scene(clip_id="r", segments=segments, alerts=alerts)
        summary = summary_fallback(scene)
        assert guard.check(" ".join(summary.lines), summary.cites, scene) == []
        for alert in alerts:
            out = explain_fallback(scene, alert)
            assert guard.check(out.rationale, out.cites, scene) == []
        assert qa_fallback(scene).answerable is False
        (
            ExplainOut.model_validate(explain_fallback(scene, alert).model_dump())
            if alerts
            else None
        )


def test_guard_number_rules_allow_rounding_and_percent_but_not_inventions():
    scene = make_scene()
    assert guard.check_text("spoof 0.91 over 7.3 seconds", scene) == []
    assert guard.check_text("about 91 percent likely", scene) == []
    assert guard.check_text("score 0.12", scene) != []
    assert guard.check_text("score 0.55", scene) != []
    assert guard.check_text("ended at 40 seconds", scene) != []


def test_offline_config_uses_only_the_local_provider():
    from echo.common.config import load_config

    config = load_config("configs/llm_offline.yaml", LLMConfig)
    assert config.fallback_order == ["local"]
