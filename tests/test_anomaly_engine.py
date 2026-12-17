import numpy as np
from scipy.signal import butter, sosfilt

from echo.anomaly.engine import AnomalyEngine
from echo.anomaly.env_mismatch import (
    claim_from_keywords,
    claim_from_llm,
    load_rules,
)
from echo.anomaly.profiles import load_profile
from echo.common.llm import LLMClient, LLMConfig, ProviderConfig
from echo.scene.schema import Scene, SceneSegment

SR = 16000
RULES = load_rules()


def noise(seconds, seed, lowpass=None):
    rng = np.random.default_rng(seed)
    wave = rng.normal(0, 0.05, int(seconds * SR))
    if lowpass:
        sos = butter(6, lowpass, btype="low", fs=SR, output="sos")
        wave = sosfilt(sos, wave)
    return wave.astype(np.float32)


def seg(start, end, **kw):
    return SceneSegment(t=(start, end), **kw)


def engine(name="government", fusions=None, client=None):
    return AnomalyEngine(load_profile(name), RULES, fusions, client)


def clean_audio():
    return noise(12.0, 1)


def test_no_alerts_on_a_clean_scene():
    scene = Scene(
        clip_id="c",
        segments=[
            seg(0, 3, speaker="S1", spoof_score=0.02, speaker_sim=1.0, text="hello"),
            seg(4, 7, speaker="S1", spoof_score=0.03, speaker_sim=0.99, text="again"),
        ],
    )
    assert engine().analyze(scene, clean_audio(), SR).alerts == []


def test_spoofed_segment_becomes_a_deepfake_alert_with_evidence():
    scene = Scene(
        clip_id="c",
        segments=[seg(0, 3, spoof_score=0.1), seg(4, 7, spoof_score=0.95)],
    )
    result = engine().analyze(scene, clean_audio(), SR)
    alert = result.alerts[0]
    assert alert.type == "deepfake" and alert.t == (4, 7)
    assert alert.evidence.segments == [1]
    assert "spoof_score" in alert.evidence.signals and "0.95" in alert.rationale


def test_speaker_drift_is_flagged_only_for_a_returning_speaker():
    scene = Scene(
        clip_id="c",
        segments=[
            seg(0, 3, speaker="S1", speaker_sim=1.0),
            seg(4, 7, speaker="S1", speaker_sim=0.5),
        ],
    )
    types = [a.type for a in engine().analyze(scene, clean_audio(), SR).alerts]
    assert types == ["speaker_inconsistency"]


def test_env_mismatch_from_keywords_and_events():
    scene = Scene(
        clip_id="c",
        segments=[seg(0, 4, text="the office meeting", events=["traffic", "horn"])],
    )
    alerts = engine().analyze(scene, clean_audio(), SR).alerts
    assert [a.type for a in alerts] == ["env_mismatch"]
    assert alerts[0].evidence.signals["clash_share"] == 1.0


def test_matching_background_gives_no_env_alert():
    scene = Scene(clip_id="c", segments=[seg(0, 4, text="office", events=["keyboard"])])
    assert engine().analyze(scene, clean_audio(), SR).alerts == []


def test_splice_alert_localizes_the_channel_change():
    audio = np.concatenate([noise(6.0, 1), noise(6.0, 2, lowpass=3400)])
    scene = Scene(
        clip_id="c",
        segments=[seg(0.2, 2.8), seg(3.2, 5.8), seg(6.2, 8.8), seg(9.2, 11.8)],
    )
    alerts = engine("defence").analyze(scene, audio, SR).alerts
    splice = [a for a in alerts if a.type == "splice"]
    assert splice and splice[0].t[0] < 6.0 < splice[0].t[1] + 0.51


def test_stricter_profile_raises_fewer_alerts():
    scene = Scene(clip_id="c", segments=[seg(0, 3, spoof_score=0.6)])
    loud = engine("defence").analyze(scene, clean_audio(), SR).alerts
    quiet = engine("enterprise").analyze(scene, clean_audio(), SR).alerts
    assert len(loud) == 1 and quiet == []


def test_every_alert_cites_real_segments():
    scene = Scene(
        clip_id="c",
        segments=[seg(0, 3, spoof_score=0.99, text="home", events=["siren"])],
    )
    result = engine("defence").analyze(scene, clean_audio(), SR)
    assert result.alerts
    Scene.model_validate(result.model_dump())


def test_keyword_claim_and_llm_fallback(tmp_path):
    assert claim_from_keywords("nothing", RULES) is None
    assert claim_from_keywords("at the market shop", RULES) == "market"
    config = LLMConfig(
        providers=[ProviderConfig(name="a", base_url="http://a", model="m")],
        fallback_order=["a"],
        cache_dir=str(tmp_path),
    )

    def reply(text):
        def transport(url, headers, payload, timeout):
            return 200, {"choices": [{"message": {"content": text}}]}

        return LLMClient(config, transport, lambda s: None)

    assert claim_from_llm("x", RULES, reply('{"setting": "home"}')) == "home"
    assert claim_from_llm("y", RULES, reply('{"setting": "mars"}')) is None
    assert claim_from_llm("z", RULES, reply("not json")) is None


def test_env_rules_table_stays_small():
    assert len(RULES.settings) <= 10
