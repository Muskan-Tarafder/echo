import pytest

from eval.metrics.anomaly import boundary_errors, false_alarm_rate, span_prf
from eval.metrics.classification import (
    confusion,
    unweighted_accuracy,
    weighted_accuracy,
)
from eval.metrics.der import der
from eval.metrics.eer import eer
from eval.metrics.events import average_precision, micro_prf
from eval.metrics.latency import percentiles, rtf
from eval.metrics.wer import cer, edit_distance, wer


def test_wer_counts_substitution_insertion_deletion():
    assert wer(["a b c d"], ["a x c"]) == pytest.approx(0.5)
    assert wer(["hello world"], ["Hello, world!"]) == 0.0


def test_wer_works_on_devanagari_and_cer_is_finer():
    ref, hyp = ["नमस्ते दोस्त"], ["नमस्ते दोस्ता"]
    assert wer(ref, hyp) == 0.5
    assert 0 < cer(ref, hyp) < 0.5


def test_edit_distance_basic():
    assert edit_distance(list("kitten"), list("sitting")) == 3


def test_eer_perfect_and_random():
    assert eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])[0] == 0.0
    assert eer([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])[0] == 1.0


def test_eer_needs_both_classes():
    with pytest.raises(ValueError):
        eer([0.1, 0.2], [0, 0])


def test_eer_partial_overlap():
    value, _ = eer([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    assert value == pytest.approx(0.5)


def test_accuracies():
    refs = ["a", "a", "a", "b"]
    preds = ["a", "a", "a", "a"]
    assert weighted_accuracy(refs, preds) == 0.75
    assert unweighted_accuracy(refs, preds) == 0.5
    assert confusion(refs, preds)["b"] == {"a": 1}


def test_micro_prf_and_average_precision():
    scores = micro_prf([{"rain"}, {"wind", "horn"}], [{"rain"}, {"wind"}])
    assert scores["precision"] == 1.0 and scores["recall"] == pytest.approx(2 / 3)
    assert average_precision([0.9, 0.8, 0.1], [1, 0, 1]) == pytest.approx(5 / 6)


def test_der_perfect_and_swapped_labels():
    ref = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]
    assert der(ref, [(0.0, 2.0, "x"), (2.0, 4.0, "y")]) == pytest.approx(0.0)


def test_der_counts_miss_false_alarm_and_confusion():
    ref = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]
    assert der(ref, [(0.0, 2.0, "x")]) == pytest.approx(0.5)
    assert der(ref, []) == pytest.approx(1.0)
    one_speaker = [(0.0, 4.0, "x")]
    assert der(ref, one_speaker) == pytest.approx(0.5)


def test_der_overlap_is_scored():
    ref = [(0.0, 2.0, "A"), (1.0, 2.0, "B")]
    hyp = [(0.0, 2.0, "x")]
    assert der(ref, hyp) == pytest.approx(1.0 / 3.0, abs=0.01)


def test_span_prf_and_boundary_error():
    truth = [[(2.0, 3.0)], [], [(1.0, 2.0)]]
    preds = [[(2.5, 3.5)], [(0.0, 1.0)], []]
    scores = span_prf(preds, truth)
    assert scores["precision"] == 0.5 and scores["recall"] == 0.5
    assert boundary_errors([(2.5, 3.5)], [(2.0, 3.0)]) == [0.5]
    assert false_alarm_rate(preds) == pytest.approx(2 / 3)


def test_latency_helpers():
    assert rtf([500.0, 500.0], [10.0, 10.0]) == pytest.approx(0.05)
    assert percentiles([1.0, 2.0, 3.0])["p50"] == 2.0
