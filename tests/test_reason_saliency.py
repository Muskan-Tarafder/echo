import numpy as np
from scipy.signal import stft

from echo.reason.grounding import build_rows, grounded_share, write_sheet
from echo.reason.reasoner import Reasoner
from echo.reason.saliency import attach_saliency, occlusion_saliency
from echo.scene.schema import Alert, Evidence, Scene, SceneSegment

SR = 16000


def band_energy(low, high):
    def score(audio):
        freqs, _, spec = stft(audio, fs=SR, nperseg=512)
        mask = (freqs >= low) & (freqs <= high)
        return float(np.abs(spec[mask]).sum())

    return score


def tone_mix(seconds=2.0):
    t = np.arange(int(seconds * SR)) / SR
    wave = 0.3 * np.sin(2 * np.pi * 1500 * t) + 0.3 * np.sin(2 * np.pi * 5000 * t)
    return wave.astype(np.float32)


def test_saliency_peaks_where_the_score_listens():
    heat, times, freqs = occlusion_saliency(tone_mix(), SR, band_energy(1000, 2000))
    row = heat.max(axis=1)
    assert 1000 <= freqs[int(row.argmax())] <= 2100
    assert row[freqs > 4500].max() < 0.1
    assert 0 <= heat.min() and heat.max() <= 1.0


def make_scene(kind="deepfake"):
    segment = SceneSegment(t=(0.5, 2.5), speaker="S1", lang="en", spoof_score=0.9)
    alert = Alert(
        id="a1",
        type=kind,
        t=(0.5, 2.5),
        score=0.9,
        evidence=Evidence(segments=[0], signals={"spoof_score": 0.9}),
    )
    return Scene(clip_id="clip", segments=[segment], alerts=[alert])


def test_png_is_written_and_linked_for_deepfake_alerts(tmp_path):
    audio = tone_mix(3.0)
    scene = attach_saliency(
        make_scene(), audio, SR, {"deepfake": band_energy(1000, 2000)}, tmp_path
    )
    path = scene.alerts[0].evidence.saliency
    assert path == "saliency/clip_a1.png"
    assert (tmp_path / path).stat().st_size > 1000


def test_other_alert_types_are_left_alone(tmp_path):
    scene = attach_saliency(
        make_scene("splice"),
        tone_mix(3.0),
        SR,
        {"deepfake": band_energy(0, 1)},
        tmp_path,
    )
    assert scene.alerts[0].evidence.saliency is None


class Echoer:
    def chat(self, messages, **params):
        return '{"rationale": "Spoof score 0.90 on S1.", "cites": [0]}'


def test_grounding_sheet_samples_alerts_and_reads_back_review(tmp_path):
    scenes = [make_scene() for _ in range(5)]
    rows = build_rows(scenes, Reasoner(Echoer()), count=3, seed=1)
    assert len(rows) == 3 and all(r["guard_ok"] for r in rows)
    sheet = tmp_path / "sheet.csv"
    rows[0]["fully_supported"], rows[1]["fully_supported"] = "yes", "no"
    write_sheet(rows, sheet)
    assert grounded_share(sheet) == 0.5
