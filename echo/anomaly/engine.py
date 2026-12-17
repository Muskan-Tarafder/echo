import numpy as np

from echo.anomaly.deepfake import deepfake_candidates
from echo.anomaly.env_mismatch import EnvRules, env_candidates
from echo.anomaly.fusion import LogisticFusion
from echo.anomaly.profiles import Profile
from echo.anomaly.speaker_consistency import speaker_candidates
from echo.anomaly.splice import flag_seams, score_seams, seam_times, splice_span
from echo.anomaly.types import Candidate
from echo.common.llm import LLMClient
from echo.scene.schema import Alert, Evidence, Scene

SIGNAL_ORDER = {
    "deepfake": ["spoof_score", "codec_jump"],
    "speaker_inconsistency": ["drift"],
    "env_mismatch": ["clash_share", "expected_missing"],
    "splice": ["seam_score"],
}
DRIFT_GAIN = 3.0
SEAM_FLOOR = 0.2


def rule_score(candidate: Candidate) -> float:
    signals = candidate.signals
    if candidate.type == "deepfake":
        return signals["spoof_score"]
    if candidate.type == "speaker_inconsistency":
        return min(1.0, signals["drift"] * DRIFT_GAIN)
    if candidate.type == "env_mismatch":
        return signals["clash_share"] * (0.5 + 0.5 * signals["expected_missing"])
    return signals["seam_score"]


def rationale(candidate: Candidate, score: float) -> str:
    shown = ", ".join(f"{k} {v:.2f}" for k, v in candidate.signals.items())
    return f"{candidate.type} alert, score {score:.2f}, from {shown}."


class AnomalyEngine:
    def __init__(
        self,
        profile: Profile,
        rules: EnvRules,
        fusions: dict[str, LogisticFusion] | None = None,
        client: LLMClient | None = None,
    ) -> None:
        self.profile = profile
        self.rules = rules
        self.fusions = fusions or {}
        self.client = client

    def candidates(self, scene: Scene, audio: np.ndarray, sr: int):
        found = deepfake_candidates(scene, audio, sr)
        found += speaker_candidates(scene)
        found += env_candidates(scene, self.rules, self.client)
        return found + self._splice_candidates(scene, audio, sr)

    def _splice_candidates(self, scene: Scene, audio: np.ndarray, sr: int):
        times = seam_times([s.t for s in scene.segments])
        seams = score_seams(audio, sr, times, self.fusions.get("splice_seam"))
        flagged = flag_seams(seams, self.profile.thresholds["splice"])
        if not flagged:
            return []
        start, end = splice_span(flagged)
        around = [
            i
            for i, s in enumerate(scene.segments)
            if s.t[1] > start - 0.5 and s.t[0] < end + 0.5
        ]
        top = max(seam.score for seam in flagged)
        return [Candidate("splice", (start, end), around, {"seam_score": top})]

    def score(self, candidate: Candidate) -> float:
        fusion = self.fusions.get(candidate.type)
        if fusion is None:
            return rule_score(candidate)
        order = SIGNAL_ORDER[candidate.type]
        values = np.array([candidate.signals[name] for name in order])
        return float(fusion.predict(values)[0])

    def analyze(self, scene: Scene, audio: np.ndarray, sr: int) -> Scene:
        alerts = []
        for candidate in self.candidates(scene, audio, sr):
            score = self.score(candidate)
            if score < self.profile.thresholds[candidate.type]:
                continue
            alerts.append(
                Alert(
                    id=f"a{len(alerts) + 1}",
                    type=candidate.type,
                    t=candidate.t,
                    score=score,
                    evidence=Evidence(
                        segments=candidate.segments, signals=candidate.signals
                    ),
                    rationale=rationale(candidate, score),
                )
            )
        return scene.model_copy(update={"alerts": alerts})
