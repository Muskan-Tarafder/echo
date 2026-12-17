from typing import Literal

from pydantic import BaseModel, Field, model_validator

AlertType = Literal[
    "deepfake", "splice", "speaker_inconsistency", "env_mismatch", "stress"
]

ATTACK_TO_ALERT = {
    "clone": "deepfake",
    "replay": "deepfake",
    "splice": "splice",
    "env_mismatch": "env_mismatch",
}


class SceneSegment(BaseModel):
    t: tuple[float, float]
    speaker: str | None = None
    lang: str | None = None
    text: str | None = None
    emotion: str | None = None
    events: list[str] = Field(default_factory=list)
    spoof_score: float | None = None
    speaker_sim: float | None = None

    @model_validator(mode="after")
    def check(self) -> "SceneSegment":
        if self.t[1] <= self.t[0]:
            raise ValueError("segment end must be after start")
        return self


class Evidence(BaseModel):
    segments: list[int] = Field(default_factory=list)
    signals: dict[str, float] = Field(default_factory=dict)
    saliency: str | None = None


class Alert(BaseModel):
    id: str
    type: AlertType
    t: tuple[float, float]
    score: float
    evidence: Evidence
    rationale: str = ""


class Scene(BaseModel):
    clip_id: str
    segments: list[SceneSegment] = Field(default_factory=list)
    alerts: list[Alert] = Field(default_factory=list)
    latency_ms: float | None = None

    @model_validator(mode="after")
    def check(self) -> "Scene":
        for alert in self.alerts:
            for index in alert.evidence.segments:
                if not 0 <= index < len(self.segments):
                    raise ValueError(f"alert {alert.id} cites missing segment")
        return self
