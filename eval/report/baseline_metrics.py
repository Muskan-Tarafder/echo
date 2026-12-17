from collections import defaultdict

from echo.data.schema import Clip
from echo.scene.schema import ATTACK_TO_ALERT, Scene, SceneSegment
from eval.metrics.anomaly import boundary_errors, false_alarm_rate, span_prf
from eval.metrics.classification import unweighted_accuracy, weighted_accuracy
from eval.metrics.der import der
from eval.metrics.eer import eer
from eval.metrics.events import micro_prf
from eval.metrics.latency import percentiles, rtf
from eval.metrics.wer import cer, wer

BASELINE_EMOTIONS = {"neutral", "happy", "angry", "sad"}
ALERT_TYPES = ("deepfake", "splice", "env_mismatch")


def domain(clip: Clip) -> str:
    return "generated" if clip.source == "generated" else "public"


def lang_group(clip: Clip) -> str:
    langs = [s.lang for s in clip.segments or [] if s.lang]
    if any("-" in lang for lang in langs):
        return "code_switch"
    return langs[0] if langs else (clip.languages[0] if clip.languages else "unk")


def scene_at(scene: Scene, start: float, end: float) -> SceneSegment | None:
    middle = (start + end) / 2
    for segment in scene.segments:
        if segment.t[0] <= middle < segment.t[1]:
            return segment
    return None


def _asr(pairs: list[tuple[Clip, Scene]]) -> dict:
    groups: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for clip, scene in pairs:
        ref = " ".join(s.text for s in clip.segments or [] if s.text)
        if not ref:
            continue
        hyp = " ".join(s.text or "" for s in scene.segments)
        refs, hyps = groups[f"{domain(clip)}/{lang_group(clip)}"]
        refs.append(ref)
        hyps.append(hyp)
    return {
        key: {"wer": wer(r, h), "cer": cer(r, h), "n": len(r)}
        for key, (r, h) in groups.items()
    }


def _lid(pairs: list[tuple[Clip, Scene]]) -> dict:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for clip, scene in pairs:
        for ref in clip.segments or []:
            if not ref.lang:
                continue
            found = scene_at(scene, ref.start, ref.end)
            pred = found.lang if found else None
            bucket = counts[domain(clip)]
            bucket[0] += 1
            bucket[1] += pred == ref.lang
            bucket[2] += pred in ref.lang.split("-")
    return {
        key: {"exact": c[1] / c[0], "component": c[2] / c[0], "n": c[0]}
        for key, c in counts.items()
    }


def _diarization(pairs: list[tuple[Clip, Scene]]) -> dict:
    scores: dict[str, list[float]] = defaultdict(list)
    for clip, scene in pairs:
        ref = [(s.start, s.end, s.speaker) for s in clip.segments or [] if s.speaker]
        if len({r[2] for r in ref}) < 2:
            continue
        hyp = [(s.t[0], s.t[1], s.speaker or "none") for s in scene.segments]
        scores[domain(clip)].append(der(ref, hyp))
    return {k: {"der": sum(v) / len(v), "n": len(v)} for k, v in scores.items()}


def _emotion(pairs: list[tuple[Clip, Scene]]) -> dict:
    refs: dict[str, list[str]] = defaultdict(list)
    preds: dict[str, list[str]] = defaultdict(list)
    for clip, scene in pairs:
        for ref in clip.segments or []:
            if ref.emotion not in BASELINE_EMOTIONS:
                continue
            found = scene_at(scene, ref.start, ref.end)
            refs[domain(clip)].append(ref.emotion)
            preds[domain(clip)].append(found.emotion if found else "none")
    return {
        key: {
            "ua": unweighted_accuracy(refs[key], preds[key]),
            "wa": weighted_accuracy(refs[key], preds[key]),
            "n": len(refs[key]),
        }
        for key in refs
    }


def _events(pairs: list[tuple[Clip, Scene]]) -> dict:
    refs: dict[str, list[set]] = defaultdict(list)
    preds: dict[str, list[set]] = defaultdict(list)
    for clip, scene in pairs:
        if clip.events is None:
            continue
        refs[domain(clip)].append({e.label for e in clip.events})
        preds[domain(clip)].append({e for s in scene.segments for e in s.events})
    return {
        key: {**micro_prf(refs[key], preds[key]), "n": len(refs[key])} for key in refs
    }


def _spoof(pairs: list[tuple[Clip, Scene]]) -> dict:
    groups: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for clip, scene in pairs:
        subset = clip.meta.get("generator_set")
        keys = [domain(clip)] + ([f"generated/{subset}"] if subset else [])
        for ref in clip.segments or []:
            if ref.bona_fide is None:
                continue
            found = scene_at(scene, ref.start, ref.end)
            score = (found.spoof_score if found else None) or 0.0
            for key in keys:
                groups[key][0].append(score)
                groups[key][1].append(int(not ref.bona_fide))
    out = {}
    for key, (scores, labels) in groups.items():
        if 0 < sum(labels) < len(labels):
            value, threshold = eer(scores, labels)
            out[key] = {"eer": value, "threshold": threshold, "n": len(labels)}
    return out


def _anomalies(pairs: list[tuple[Clip, Scene]]) -> dict:
    out = {}
    labeled = [(c, s) for c, s in pairs if c.attacks is not None]
    for kind in ALERT_TYPES:
        truth, preds = [], []
        for clip, scene in labeled:
            truth.append(
                [
                    (a.start, a.end)
                    for a in clip.attacks
                    if ATTACK_TO_ALERT[a.type] == kind
                ]
            )
            preds.append([a.t for a in scene.alerts if a.type == kind])
        result = span_prf(preds, truth)
        errors = [
            e for p, t in zip(preds, truth, strict=True) for e in boundary_errors(p, t)
        ]
        result["boundary_error_mean"] = sum(errors) / len(errors) if errors else None
        clean = [p for p, (c, _) in zip(preds, labeled, strict=True) if not c.attacks]
        result["false_alarm_rate_clean"] = false_alarm_rate(clean)
        result["n_attacks"] = sum(len(t) for t in truth)
        out[kind] = result
    return out


def _latency(pairs: list[tuple[Clip, Scene]]) -> dict:
    timed = [(c, s) for c, s in pairs if s.latency_ms is not None]
    latencies = [s.latency_ms for _, s in timed]
    durations = [c.duration for c, _ in timed]
    return {"rtf": rtf(latencies, durations), **percentiles(latencies), "n": len(timed)}


def compute_metrics(clips: list[Clip], scenes: dict[str, Scene]) -> dict:
    pairs = [(c, scenes[c.id]) for c in clips if c.id in scenes]
    return {
        "asr": _asr(pairs),
        "lid": _lid(pairs),
        "diarization": _diarization(pairs),
        "emotion": _emotion(pairs),
        "events": _events(pairs),
        "spoof": _spoof(pairs),
        "anomalies": _anomalies(pairs),
        "latency": _latency(pairs),
        "clips_scored": len(pairs),
    }
