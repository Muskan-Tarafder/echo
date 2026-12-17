import json
from pathlib import Path

import numpy as np

from echo.baseline.components import AsrResult, Components
from echo.baseline.config import BaselineConfig
from echo.common.config import load_yaml

EMOTION_NAMES = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}
AASIST_SAMPLES = 64600


def audioset_to_event(path: str = "configs/events.yaml") -> dict[str, str]:
    mapping = {}
    for label, sources in load_yaml(path)["classes"].items():
        for name in sources.get("audioset", []):
            mapping[name] = label
    return mapping


class SileroVAD:
    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()

    def regions(self, audio: np.ndarray, sr: int) -> list[tuple[float, float]]:
        import torch
        from silero_vad import get_speech_timestamps

        found = get_speech_timestamps(
            torch.from_numpy(audio), self.model, sampling_rate=sr, return_seconds=True
        )
        return [(item["start"], item["end"]) for item in found]


class WhisperASR:
    def __init__(self, name: str, device: str) -> None:
        import whisper

        self.model = whisper.load_model(
            name.split("/")[-1].replace("whisper-", ""), device
        )
        self.fp16 = device != "cpu"

    def transcribe(self, audio: np.ndarray, sr: int) -> AsrResult:
        result = self.model.transcribe(audio, fp16=self.fp16)
        return AsrResult(text=result["text"].strip(), lang=result["language"])


class PyannoteDiarizer:
    def __init__(self, name: str, device: str, token: str | None) -> None:
        import torch
        from pyannote.audio import Pipeline

        self.pipeline = Pipeline.from_pretrained(name, use_auth_token=token)
        self.pipeline.to(torch.device(device))

    def turns(self, audio: np.ndarray, sr: int) -> list[tuple[float, float, str]]:
        import torch

        wave = torch.from_numpy(audio).unsqueeze(0)
        result = self.pipeline({"waveform": wave, "sample_rate": sr})
        return [
            (turn.start, turn.end, speaker)
            for turn, _, speaker in result.itertracks(yield_label=True)
        ]


class HFEmotion:
    def __init__(self, name: str, device: str) -> None:
        from transformers import pipeline

        self.pipe = pipeline("audio-classification", model=name, device=device)

    def classify(self, audio: np.ndarray, sr: int) -> str:
        best = self.pipe({"raw": audio, "sampling_rate": sr}, top_k=1)[0]
        return EMOTION_NAMES.get(best["label"], best["label"])


class ASTEvents:
    def __init__(self, name: str, device: str) -> None:
        from transformers import pipeline

        self.pipe = pipeline("audio-classification", model=name, device=device)
        self.mapping = audioset_to_event()

    def tag(self, audio: np.ndarray, sr: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for item in self.pipe({"raw": audio, "sampling_rate": sr}, top_k=15):
            label = self.mapping.get(item["label"])
            if label:
                scores[label] = max(scores.get(label, 0.0), item["score"])
        return list(scores.items())


class AASISTSpoof:
    def __init__(self, repo: str, device: str) -> None:
        import sys

        import torch

        root = Path(repo)
        sys.path.insert(0, str(root))
        from models.AASIST import Model

        config = json.loads((root / "config" / "AASIST.conf").read_text())
        self.model = Model(config["model_config"]).to(device)
        weights = torch.load(root / "models" / "weights" / "AASIST.pth", device)
        self.model.load_state_dict(weights)
        self.model.eval()
        self.device = device

    def score(self, audio: np.ndarray, sr: int) -> float:
        import torch

        wave = np.resize(audio, AASIST_SAMPLES).astype(np.float32)
        batch = torch.from_numpy(wave).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, logits = self.model(batch)
        return float(torch.softmax(logits, dim=-1)[0, 0])


def build_components(
    config: BaselineConfig,
    device: str = "cuda",
    token: str | None = None,
    aasist_repo: str = "third_party/aasist",
) -> Components:
    models = config.models
    return Components(
        vad=SileroVAD(),
        asr=WhisperASR(models["asr"], device),
        diarizer=PyannoteDiarizer(models["diarization"], device, token),
        emotion=HFEmotion(models["emotion"], device),
        events=ASTEvents(models["events"], device),
        spoof=AASISTSpoof(aasist_repo, device),
    )
