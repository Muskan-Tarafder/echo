import numpy as np

from echo.gen.config import load_generators
from echo.gen.tts import dummy_synthesizer
from echo.gen.voices import (
    alternative_voice,
    build_voice_bank,
    pick_speakers,
    primary_lang,
)


def make_bank():
    return build_voice_bank(load_generators(), ["hi", "en", "ta"], 20, seed=3)


def test_primary_lang_prefers_indic():
    assert primary_lang(["hi", "en", "hi-en"]) == "hi"
    assert primary_lang(["en"]) == "en"
    assert primary_lang(["ta", "en", "ta-en"]) == "ta"


def test_identity_lives_in_one_pool_only():
    pools: dict[str, set[str]] = {}
    for voice in make_bank():
        pools.setdefault(voice.identity, set()).add(voice.pool)
    assert all(len(p) == 1 for p in pools.values())


def test_heldout_generators_only_in_test_pool():
    heldout = set(load_generators().names("heldout"))
    used = {v.pool for v in make_bank() if v.generator in heldout}
    assert used == {"test"}


def test_every_pool_is_filled():
    pools = {v.pool for v in make_bank() if v.lang == "hi"}
    assert pools == {"train", "val", "test"}


def test_bank_is_reproducible():
    assert make_bank() == make_bank()


def test_pick_speakers_gives_distinct_identities():
    bank = make_bank()
    rng = np.random.default_rng(0)
    allowed = {"indic_parler_tts", "xtts_v2"}
    speakers = pick_speakers(bank, "train", "hi", 4, allowed, rng)
    assert len({s.identity for s in speakers}) == 4


def test_alternative_voice_is_same_person_other_generator():
    bank = make_bank()
    rng = np.random.default_rng(0)
    allowed = set(load_generators().generators)
    base = next(v for v in bank if v.pool == "test" and v.lang == "hi")
    other = alternative_voice(bank, base, allowed, rng)
    assert other.identity == base.identity
    assert other.generator != base.generator


def test_synthesizer_clone_uses_reference_of_base():
    bank = make_bank()
    by_id = {v.id: v for v in bank}
    cloned = next(v for v in bank if v.clone_of)
    synth = dummy_synthesizer(list(load_generators().generators))
    audio = synth.say("namaste dost", cloned, "hi", "neutral", by_id)
    assert audio.dtype == np.float32 and len(audio) > 0
    assert cloned.clone_of in synth.references
