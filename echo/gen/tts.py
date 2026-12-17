from typing import Protocol

import numpy as np

from echo.common.audio import TARGET_SR, resample
from echo.gen.voices import BASE_GENERATOR, Voice

REFERENCE_TEXT = "The quick brown fox jumps over the lazy dog near the river."


class TTSAdapter(Protocol):
    def synthesize(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        reference: tuple[np.ndarray, int, str] | None,
    ) -> tuple[np.ndarray, int]: ...


class DummyTTS:
    def __init__(self, sample_rate: int = TARGET_SR) -> None:
        self.sample_rate = sample_rate

    def synthesize(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        reference: tuple[np.ndarray, int, str] | None = None,
    ) -> tuple[np.ndarray, int]:
        seed = sum(ord(c) for c in voice.identity)
        pitch = 110.0 + (seed % 120)
        seconds = max(0.4, 0.06 * len(text))
        times = np.arange(int(seconds * self.sample_rate)) / self.sample_rate
        envelope = np.hanning(len(times))
        wave = 0.3 * envelope * np.sin(2 * np.pi * pitch * times)
        return wave.astype(np.float32), self.sample_rate


class ParlerTTS:
    model_name = "ai4bharat/indic-parler-tts"

    def __init__(self, device: str = "cuda") -> None:
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self.device = device
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            self.model_name
        ).to(device)
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.desc_tokenizer = AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )

    def synthesize(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        reference: tuple[np.ndarray, int, str] | None = None,
    ) -> tuple[np.ndarray, int]:
        description = f"{voice.description} The speaker sounds {emotion}."
        desc = self.desc_tokenizer(description, return_tensors="pt").to(self.device)
        prompt = self.prompt_tokenizer(text, return_tensors="pt").to(self.device)
        out = self.model.generate(
            input_ids=desc.input_ids,
            attention_mask=desc.attention_mask,
            prompt_input_ids=prompt.input_ids,
            prompt_attention_mask=prompt.attention_mask,
        )
        audio = out.cpu().numpy().squeeze().astype(np.float32)
        return audio, int(self.model.config.sampling_rate)


class XTTSv2:
    def __init__(self, device: str = "cuda") -> None:
        from TTS.api import TTS

        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    def synthesize(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        reference: tuple[np.ndarray, int, str] | None = None,
    ) -> tuple[np.ndarray, int]:
        import os
        import tempfile

        import soundfile as sf

        if reference is None:
            raise ValueError("XTTS needs a reference clip")
        with tempfile.TemporaryDirectory() as folder:
            ref_path = os.path.join(folder, "ref.wav")
            sf.write(ref_path, reference[0], reference[1])
            wave = self.tts.tts(text=text, speaker_wav=ref_path, language=lang)
        return np.asarray(wave, dtype=np.float32), 24000


class IndicF5:
    def __init__(self, device: str = "cuda") -> None:
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            "ai4bharat/IndicF5", trust_remote_code=True
        ).to(device)

    def synthesize(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        reference: tuple[np.ndarray, int, str] | None = None,
    ) -> tuple[np.ndarray, int]:
        import os
        import tempfile

        import soundfile as sf

        if reference is None:
            raise ValueError("IndicF5 needs a reference clip")
        with tempfile.TemporaryDirectory() as folder:
            ref_path = os.path.join(folder, "ref.wav")
            sf.write(ref_path, reference[0], reference[1])
            wave = self.model(text, ref_audio_path=ref_path, ref_text=reference[2])
        wave = np.asarray(wave)
        if wave.dtype == np.int16:
            wave = wave.astype(np.float32) / 32768.0
        return wave.astype(np.float32), 24000


class MMSTTS:
    models = {"hi": "facebook/mms-tts-hin", "en": "facebook/mms-tts-eng"}

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.loaded: dict = {}

    def _load(self, lang: str):
        if lang not in self.loaded:
            from transformers import AutoTokenizer, VitsModel

            name = self.models[lang]
            model = VitsModel.from_pretrained(name).to(self.device)
            self.loaded[lang] = (model, AutoTokenizer.from_pretrained(name))
        return self.loaded[lang]

    def synthesize(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        reference: tuple[np.ndarray, int, str] | None = None,
    ) -> tuple[np.ndarray, int]:
        import torch

        model, tokenizer = self._load(voice.lang)
        inputs = tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            wave = model(**inputs).waveform
        return wave.squeeze().cpu().numpy().astype(np.float32), int(
            model.config.sampling_rate
        )


def make_adapter(name: str, device: str = "cuda") -> TTSAdapter:
    if name == "dummy":
        return DummyTTS()
    if name == "indic_parler_tts":
        return ParlerTTS(device)
    if name == "xtts_v2":
        return XTTSv2(device)
    if name == "indicf5":
        return IndicF5(device)
    if name == "mms_tts":
        return MMSTTS(device)
    raise KeyError(name)


class Synthesizer:
    def __init__(self, adapters: dict[str, TTSAdapter]) -> None:
        self.adapters = adapters
        self.references: dict[str, tuple[np.ndarray, int, str]] = {}

    def _reference(self, voice: Voice, bank: dict[str, Voice]):
        base = bank[voice.clone_of]
        if base.id not in self.references:
            adapter = self.adapters[base.generator]
            args = (REFERENCE_TEXT, base, base.lang, "neutral", None)
            wave, sr = adapter.synthesize(*args)
            self.references[base.id] = (wave, sr, REFERENCE_TEXT)
        return self.references[base.id]

    def say(
        self,
        text: str,
        voice: Voice,
        lang: str,
        emotion: str,
        bank: dict[str, Voice],
    ) -> np.ndarray:
        reference = self._reference(voice, bank) if voice.clone_of else None
        adapter = self.adapters[voice.generator]
        spoken = lang.split("-")[0]
        audio, sr = adapter.synthesize(text, voice, spoken, emotion, reference)
        return resample(audio, sr, TARGET_SR)


def dummy_synthesizer(generator_names: list[str]) -> Synthesizer:
    shared = DummyTTS()
    adapters = {name: shared for name in generator_names}
    adapters[BASE_GENERATOR] = shared
    return Synthesizer(adapters)
