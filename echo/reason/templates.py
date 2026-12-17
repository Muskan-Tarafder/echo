from echo.reason.schemas import ExplainOut, QAOut, SummaryOut
from echo.scene.schema import Alert, Scene


def explain_fallback(scene: Scene, alert: Alert) -> ExplainOut:
    signals = ", ".join(f"{k} {v:.2f}" for k, v in alert.evidence.signals.items())
    cites = [i for i in alert.evidence.segments if 0 <= i < len(scene.segments)]
    text = (
        f"{alert.type} alert, score {alert.score:.2f}, "
        f"from {alert.t[0]:.2f} to {alert.t[1]:.2f} seconds."
    )
    if signals:
        text += f" Signals: {signals}."
    return ExplainOut(rationale=text, cites=cites[:5] or [0][: len(scene.segments)])


def summary_fallback(scene: Scene) -> SummaryOut:
    speakers = sorted({s.speaker for s in scene.segments if s.speaker})
    langs = sorted({s.lang for s in scene.segments if s.lang})
    end = max((s.t[1] for s in scene.segments), default=0.0)
    lines = [
        f"{len(scene.segments)} speech segments over {end:.2f} seconds.",
        f"Speakers: {', '.join(speakers) or 'none identified'}.",
        f"Languages: {', '.join(langs) or 'none identified'}.",
    ]
    if scene.alerts:
        kinds = ", ".join(sorted({a.type for a in scene.alerts}))
        lines.append(f"{len(scene.alerts)} alerts raised: {kinds}.")
    return SummaryOut(lines=lines, cites=list(range(min(5, len(scene.segments)))))


def qa_fallback(scene: Scene) -> QAOut:
    return QAOut(
        answer="I cannot answer that from this scene.", cites=[], answerable=False
    )
