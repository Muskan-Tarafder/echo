from pydantic import BaseModel

from echo.common.config import load_config


class Thresholds(BaseModel):
    spoof: float
    event_score: float
    min_region_s: float


class BaselineConfig(BaseModel):
    models: dict[str, str]
    thresholds: Thresholds
    keywords: dict[str, list[str]]


def load_baseline(path: str = "configs/baseline.yaml") -> BaselineConfig:
    return load_config(path, BaselineConfig)
