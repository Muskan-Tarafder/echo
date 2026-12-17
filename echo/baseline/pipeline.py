import time

import numpy as np

from echo.baseline.components import Components
from echo.baseline.config import BaselineConfig
from echo.gen.config import SettingFile
from echo.scene.schema import Alert, Evidence, Scene, SceneSegment


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def speaker_for(
    region: tuple[float, float], turns: list[tuple[float, float, str]]
) -> str | None:
    best, best_overlap = None, 0.0
    for start, end, speaker in turns:
        shared = overlap(region, (start, end))
        if shared > best_overlap:
            best, best_overlap = speaker, shared
    return best


def claimed_setting(text: str, keywords: dict[str, list[str]]) -> str | None:
    lowered = text.lower()
    counts = {
        setting: sum(lowered.count(word.lower()) for word in words)
        for setting, words in keywords.items()
    }
    best = max(counts, key=lambda s: counts[s])
    return best if counts[best] > 0 else None


class BaselinePipeline:
    def __init__(
        self, parts: Components, config: BaselineConfig, settings: SettingFile
    ) -> None:
        self.parts = parts
        self.config = config
        self.settings = settings

    def run(self, audio: np.ndarray, sr: int, clip_id: str) -> Scene:
        began = time.perf_counter()
        turns = self.parts.diarizer.turns(audio, sr)
        segments = [
            self._segment(audio, sr, region, turns)
            for region in self.parts.vad.regions(audio, sr)
            if region[1] - region[0] >= self.config.thresholds.min_region_s
        ]
        alerts = self._deepfake_alerts(segments)
        alerts += self._env_alerts(segments, len(audio) / sr, len(alerts))
        elapsed = (time.perf_counter() - began) * 1000
        return Scene(
            clip_id=clip_id, segments=segments, alerts=alerts, latency_ms=elapsed
        )

    def _segment(self, audio, sr, region, turns) -> SceneSegment:
        piece = audio[int(region[0] * sr) : int(region[1] * sr)]
        heard = self.parts.asr.transcribe(piece, sr)
        floor = self.config.thresholds.event_score
        tags = self.parts.events.tag(piece, sr)
        return SceneSegment(
            t=region,
            speaker=speaker_for(region, turns),
            lang=heard.lang,
            text=heard.text,
            emotion=self.parts.emotion.classify(piece, sr),
            events=sorted({label for label, score in tags if score >= floor}),
            spoof_score=self.parts.spoof.score(piece, sr),
        )

    def _deepfake_alerts(self, segments: list[SceneSegment]) -> list[Alert]:
        limit = self.config.thresholds.spoof
        alerts = []
        for index, segment in enumerate(segments):
            if segment.spoof_score is None or segment.spoof_score < limit:
                continue
            alerts.append(
                Alert(
                    id=f"a{len(alerts) + 1}",
                    type="deepfake",
                    t=segment.t,
                    score=segment.spoof_score,
                    evidence=Evidence(
                        segments=[index], signals={"spoof_score": segment.spoof_score}
                    ),
                    rationale=(
                        f"Spoof score {segment.spoof_score:.2f} is at or above "
                        f"the threshold {limit:.2f}."
                    ),
                )
            )
        return alerts

    def _env_alerts(
        self, segments: list[SceneSegment], duration: float, taken: int
    ) -> list[Alert]:
        text = " ".join(s.text or "" for s in segments)
        claimed = claimed_setting(text, self.config.keywords)
        if claimed is None or claimed not in self.settings.settings:
            return []
        heard = {label for s in segments for label in s.events}
        expected = set(self.settings.settings[claimed])
        clashing = set()
        for other in self.settings.clashes.get(claimed, []):
            clashing |= set(self.settings.settings[other])
        if heard & expected or not heard & clashing:
            return []
        share = len(heard & clashing) / len(heard)
        return [
            Alert(
                id=f"a{taken + 1}",
                type="env_mismatch",
                t=(0.0, duration),
                score=share,
                evidence=Evidence(
                    segments=list(range(len(segments))), signals={"clash_share": share}
                ),
                rationale=(
                    f"Speech suggests a {claimed} setting but the background "
                    f"sounds are {', '.join(sorted(heard & clashing))}."
                ),
            )
        ]
