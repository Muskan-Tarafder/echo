from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class AsrResult:
    text: str
    lang: str


class VAD(Protocol):
    def regions(self, audio: np.ndarray, sr: int) -> list[tuple[float, float]]: ...


class ASR(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int) -> AsrResult: ...


class Diarizer(Protocol):
    def turns(self, audio: np.ndarray, sr: int) -> list[tuple[float, float, str]]: ...


class EmotionModel(Protocol):
    def classify(self, audio: np.ndarray, sr: int) -> str: ...


class EventTagger(Protocol):
    def tag(self, audio: np.ndarray, sr: int) -> list[tuple[str, float]]: ...


class SpoofModel(Protocol):
    def score(self, audio: np.ndarray, sr: int) -> float: ...


@dataclass
class Components:
    vad: VAD
    asr: ASR
    diarizer: Diarizer
    emotion: EmotionModel
    events: EventTagger
    spoof: SpoofModel
