import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from echo.anomaly.features import (
    feature_distance,
    feature_vector,
    rolloff_khz,
)
from echo.anomaly.fusion import (
    LogisticFusion,
    PlattCalibrator,
    threshold_at_false_alarm,
)
from echo.anomaly.splice import (
    flag_seams,
    score_seams,
    seam_times,
    splice_span,
)
from eval.metrics.eer import roc_auc

SR = 16000


def noise(seconds, seed, lowpass=None, level=0.05):
    rng = np.random.default_rng(seed)
    wave = rng.normal(0, level, int(seconds * SR))
    if lowpass:
        sos = butter(6, lowpass, btype="low", fs=SR, output="sos")
        wave = sosfilt(sos, wave)
    return wave.astype(np.float32)


def test_rolloff_sees_a_bandlimited_channel():
    wide = noise(2.0, 0)
    narrow = noise(2.0, 0, lowpass=3400)
    assert rolloff_khz(narrow, SR) < rolloff_khz(wide, SR) - 2


def test_features_are_stable_for_same_source():
    a, b = noise(3.0, 1), noise(3.0, 2)
    assert feature_distance(feature_vector(a, SR), feature_vector(b, SR)) < 1.0


def test_silent_audio_does_not_crash():
    assert np.isfinite(feature_vector(np.zeros(SR), SR)).all()


def test_seam_times_are_gap_midpoints():
    assert seam_times([(0.0, 1.0), (1.5, 3.0), (3.2, 4.0)]) == [1.25, 3.1]


def test_channel_change_scores_higher_than_same_channel():
    same = np.concatenate([noise(3.0, 1), noise(3.0, 2)])
    changed = np.concatenate([noise(3.0, 1), noise(3.0, 2, lowpass=3400)])
    low = score_seams(same, SR, [3.0])[0].score
    high = score_seams(changed, SR, [3.0])[0].score
    assert high > low + 0.3


def test_seams_too_close_to_the_edge_are_skipped():
    assert score_seams(noise(3.0, 1), SR, [0.1, 2.95]) == []


def test_flag_and_span():
    audio = np.concatenate([noise(3.0, 1), noise(3.0, 2, lowpass=3400)])
    seams = score_seams(audio, SR, [1.0, 3.0, 5.0])
    flagged = flag_seams(seams, 0.5)
    assert [s.time for s in flagged] == [3.0]
    start, end = splice_span(flagged)
    assert start < 3.0 < end
    assert splice_span(seams[:2]) == (1.0, 3.0)


def test_logistic_fusion_learns_a_clear_rule_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (400, 3))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(float)
    model = LogisticFusion().fit(x, y)
    assert roc_auc(list(model.predict(x)), list(y.astype(int))) > 0.95
    model.save(tmp_path / "m.json")
    again = LogisticFusion.load(tmp_path / "m.json")
    assert np.allclose(again.predict(x[:5]), model.predict(x[:5]))


def test_platt_calibration_is_monotone_and_bounded():
    rng = np.random.default_rng(1)
    scores = np.concatenate([rng.normal(0.3, 0.1, 200), rng.normal(0.7, 0.1, 200)])
    labels = np.concatenate([np.zeros(200), np.ones(200)])
    calibrated = (
        PlattCalibrator().fit(scores, labels).predict(np.array([0.2, 0.5, 0.8]))
    )
    assert calibrated[0] < calibrated[1] < calibrated[2]
    assert 0 <= calibrated[0] and calibrated[2] <= 1


def test_threshold_respects_false_alarm_budget():
    rng = np.random.default_rng(2)
    scores = np.concatenate([rng.uniform(0, 0.6, 1000), rng.uniform(0.4, 1, 1000)])
    labels = np.concatenate([np.zeros(1000), np.ones(1000)])
    cut = threshold_at_false_alarm(scores, labels, 0.05)
    assert (scores[labels == 0] >= cut).mean() == pytest.approx(0.05, abs=0.01)
