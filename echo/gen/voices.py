import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from echo.gen.config import GeneratorFile

BASE_GENERATOR = "indic_parler_tts"
PITCHES = ["low", "medium", "high"]
LANG_NAMES = {"hi": "Hindi", "en": "English", "ta": "Tamil", "te": "Telugu"}


class Voice(BaseModel):
    id: str
    generator: str
    lang: str
    gender: str
    description: str
    clone_of: str | None = None
    pool: str

    @property
    def identity(self) -> str:
        return self.clone_of or self.id


def primary_lang(mix: list[str]) -> str:
    for tag in mix:
        base = tag.split("-")[0]
        if base != "en":
            return base
    return "en"


def _pools(count: int, rng: np.random.Generator) -> list[str]:
    order = rng.permutation(count)
    held = max(1, count // 10) if count >= 3 else 0
    pools = ["train"] * count
    for rank, index in enumerate(order[: 2 * held]):
        pools[int(index)] = "test" if rank < held else "val"
    return pools


def _base_voices(langs: list[str], per_lang: int, rng: np.random.Generator):
    voices = []
    for lang in langs:
        pools = _pools(per_lang, rng)
        for index in range(per_lang):
            gender = "female" if index % 2 == 0 else "male"
            pitch = PITCHES[int(rng.integers(len(PITCHES)))]
            description = (
                f"A {gender} {LANG_NAMES.get(lang, lang)} speaker with a {pitch} "
                "voice, clear audio, close microphone."
            )
            voices.append(
                Voice(
                    id=f"voice_{lang}_{index:03d}",
                    generator=BASE_GENERATOR,
                    lang=lang,
                    gender=gender,
                    description=description,
                    pool=pools[index],
                )
            )
    return voices


def _own_voices(name: str, gen, langs: list[str]) -> list[Voice]:
    if name == BASE_GENERATOR:
        return []
    if gen.role != "heldout":
        raise ValueError(f"{name}: only held-out generators may skip cloning")
    return [
        Voice(
            id=f"{name}__{lang}",
            generator=name,
            lang=lang,
            gender="unknown",
            description="",
            pool="test",
        )
        for lang in langs
        if lang in gen.langs
    ]


def build_voice_bank(
    generators: GeneratorFile, langs: list[str], per_lang: int, seed: int
) -> list[Voice]:
    rng = np.random.default_rng(seed)
    bases = _base_voices(langs, per_lang, rng)
    bank = list(bases)
    for name, gen in generators.generators.items():
        if not gen.clones:
            bank += _own_voices(name, gen, langs)
            continue
        for base in bases:
            if base.lang not in gen.langs:
                continue
            if gen.role == "heldout" and base.pool != "test":
                continue
            bank.append(
                base.model_copy(
                    update={
                        "id": f"{name}__{base.id}",
                        "generator": name,
                        "clone_of": base.id,
                    }
                )
            )
    return bank


def write_voices(path: str | Path, bank: list[Voice]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        for voice in bank:
            handle.write(voice.model_dump_json() + "\n")


def read_voices(path: str | Path) -> list[Voice]:
    with open(path, encoding="utf-8") as handle:
        return [Voice(**json.loads(line)) for line in handle if line.strip()]


def pick_speakers(
    bank: list[Voice],
    pool: str,
    lang: str,
    count: int,
    allowed: set[str],
    rng: np.random.Generator,
) -> list[Voice]:
    by_identity: dict[str, list[Voice]] = {}
    for voice in bank:
        if voice.pool == pool and voice.lang == lang and voice.generator in allowed:
            by_identity.setdefault(voice.identity, []).append(voice)
    identities = sorted(by_identity)
    if len(identities) < count:
        raise ValueError(f"only {len(identities)} {lang} identities in {pool}")
    chosen = rng.choice(len(identities), size=count, replace=False)
    picks = []
    for index in chosen:
        options = by_identity[identities[int(index)]]
        picks.append(options[int(rng.integers(len(options)))])
    return picks


def alternative_voice(
    bank: list[Voice], voice: Voice, allowed: set[str], rng: np.random.Generator
) -> Voice | None:
    options = [
        v
        for v in bank
        if v.identity == voice.identity
        and v.generator != voice.generator
        and v.generator in allowed
    ]
    if not options:
        return None
    return options[int(rng.integers(len(options)))]
