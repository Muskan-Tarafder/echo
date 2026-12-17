from pydantic import BaseModel

from echo.common.config import load_config


class Scenario(BaseModel):
    description: str
    settings: list[str]
    speakers: tuple[int, int]
    turns: tuple[int, int]


class ScenarioFile(BaseModel):
    scenarios: dict[str, Scenario]
    language_mixes: list[list[str]]
    emotions: list[str]


class SettingFile(BaseModel):
    settings: dict[str, list[str]]
    clashes: dict[str, list[str]]


class Generator(BaseModel):
    role: str
    langs: list[str]
    clones: bool


class GeneratorFile(BaseModel):
    generators: dict[str, Generator]

    def names(self, role: str) -> list[str]:
        return [n for n, g in self.generators.items() if g.role == role]


class AcousticsConfig(BaseModel):
    snr_db: tuple[float, float]
    rooms: dict[str, float]
    codecs: list[str]
    gap_s: tuple[float, float]
    overlap_prob: float
    overlap_s: tuple[float, float]


def load_scenarios(path: str = "configs/gen/scenarios.yaml") -> ScenarioFile:
    return load_config(path, ScenarioFile)


def load_settings(path: str = "configs/gen/settings.yaml") -> SettingFile:
    return load_config(path, SettingFile)


def load_generators(path: str = "configs/gen/generators.yaml") -> GeneratorFile:
    return load_config(path, GeneratorFile)


def load_acoustics(path: str = "configs/gen/acoustics.yaml") -> AcousticsConfig:
    return load_config(path, AcousticsConfig)
