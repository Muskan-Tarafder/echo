from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from echo.common.audio import TARGET_SR, resample
from echo.data.schema import Attack, Clip, Event, write_manifest
from echo.gen import attacks as atk
from echo.gen.acoustics import (
    add_noise_floor,
    apply_codec,
    apply_room,
    mix_background,
)
from echo.gen.assemble import TurnAudio, assemble
from echo.gen.config import (
    AcousticsConfig,
    GeneratorFile,
    SettingFile,
)
from echo.gen.pools import EventPool, RealPool
from echo.gen.scripts import Script, script_split
from echo.gen.tts import Synthesizer
from echo.gen.voices import (
    Voice,
    pick_speakers,
    primary_lang,
)

MIN_REAL_CLIPS = 3


@dataclass
class Context:
    bank: list[Voice]
    synth: Synthesizer
    generators: GeneratorFile
    acoustics: AcousticsConfig
    settings: SettingFile
    events: EventPool
    real: RealPool
    real_speaker_rate: float = 0.35
    by_id: dict[str, Voice] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {v.id: v for v in self.bank}


@dataclass
class Speaker:
    label: str
    voice: Voice | None
    real_id: str | None


def choose_speakers(
    script: Script, split: str, allowed: set[str], ctx: Context, rng
) -> list[Speaker]:
    lang = primary_lang(script.mix)
    voices = pick_speakers(ctx.bank, split, lang, len(script.speakers), allowed, rng)
    real_ids = ctx.real.speakers(split, lang, MIN_REAL_CLIPS)
    speakers = []
    for voice in voices:
        use_real = real_ids and rng.random() < ctx.real_speaker_rate
        taken = {s.real_id for s in speakers}
        free = [r for r in real_ids if r not in taken]
        if use_real and free:
            real = free[int(rng.integers(len(free)))]
            speakers.append(Speaker(real, None, real))
        else:
            speakers.append(Speaker(voice.identity, voice, None))
    return speakers


def render_turns(
    script: Script, speakers: list[Speaker], split: str, ctx: Context, rng
) -> list[TurnAudio]:
    by_name = dict(zip(script.speakers, speakers, strict=True))
    lang = primary_lang(script.mix)
    turns = []
    for turn in script.turns:
        who = by_name[turn.speaker]
        if who.real_id:
            audio, text = ctx.real.sample(split, lang, who.real_id, rng)
            turns.append(TurnAudio(who.label, lang, text, None, audio, True, None))
            continue
        audio = ctx.synth.say(turn.text, who.voice, turn.lang, turn.emotion, ctx.by_id)
        generator = who.voice.generator
        turns.append(
            TurnAudio(
                who.label, turn.lang, turn.text, turn.emotion, audio, False, generator
            )
        )
    return turns


def pick_background(setting: str, ctx: Context, rng) -> list[str]:
    wanted = ctx.settings.settings[setting]
    available = [label for label in wanted if label in ctx.events.labels()]
    if not available:
        return []
    count = min(len(available), int(rng.integers(1, 3)))
    chosen = rng.choice(len(available), size=count, replace=False)
    return [available[int(i)] for i in chosen]


def add_background(
    audio: np.ndarray, labels: list[str], snr_db: float, ctx: Context, rng
) -> tuple[np.ndarray, list[Event]]:
    events = []
    for label in labels:
        length = len(audio)
        span = int(length * rng.uniform(0.4, 1.0))
        start = int(rng.integers(0, length - span + 1))
        audio = mix_background(
            audio, ctx.events.sample(label, rng), start, start + span, snr_db
        )
        events.append(
            Event(start=start / TARGET_SR, end=(start + span) / TARGET_SR, label=label)
        )
    return audio, events


def clone_candidates(speakers: list[Speaker]) -> list[str]:
    return [s.real_id for s in speakers if s.real_id]


def apply_clone(
    turns: list[TurnAudio],
    speakers: list[Speaker],
    script: Script,
    allowed: set[str],
    ctx: Context,
    rng,
) -> tuple[int, str, str] | None:
    targets = clone_candidates(speakers)
    cloners = [
        n
        for n in ctx.generators.generators
        if ctx.generators.generators[n].clones and n in allowed
    ]
    if not targets or not cloners:
        return None
    target = targets[int(rng.integers(len(targets)))]
    indexes = [i for i, t in enumerate(turns) if t.speaker == target]
    index = indexes[int(rng.integers(len(indexes)))]
    generator = cloners[int(rng.integers(len(cloners)))]
    source = turns[index]
    reference = (source.audio, TARGET_SR, source.text)
    voice = Voice(
        id=f"clone_{target}",
        generator=generator,
        lang=turns[index].lang,
        gender="unknown",
        description="",
        clone_of=target,
        pool="test",
    )
    adapter = ctx.synth.adapters[generator]
    text = script.turns[index].text
    wave, sr = adapter.synthesize(text, voice, source.lang, "neutral", reference)
    audio = resample(wave, sr, TARGET_SR)
    turns[index] = TurnAudio(target, source.lang, text, None, audio, False, generator)
    return index, target, generator


def build_scene(
    script: Script,
    split: str,
    ctx: Context,
    scene_id: str,
    seed: int,
    attack: str | None = None,
    donor: tuple[np.ndarray, Clip] | None = None,
) -> tuple[np.ndarray, Clip]:
    rng = np.random.default_rng(seed)
    attack_rng = np.random.default_rng(seed + 1)
    train_gens = set(ctx.generators.names("train"))
    use_heldout = split == "test" and rng.random() < 0.5
    allowed = train_gens | (
        set(ctx.generators.names("heldout")) if use_heldout else set()
    )
    speakers = choose_speakers(script, split, allowed, ctx, rng)
    turns = render_turns(script, speakers, split, ctx, rng)
    cloned = None
    if attack == "clone":
        cloned = apply_clone(turns, speakers, script, allowed, ctx, attack_rng)
        if cloned is None:
            attack = None
    mix, segments = assemble(turns, ctx.acoustics, rng)
    claimed = script.setting
    actual = claimed
    if attack == "env_mismatch":
        actual = ctx.settings.clashes[claimed][
            int(attack_rng.integers(len(ctx.settings.clashes[claimed])))
        ]
    room = list(ctx.acoustics.rooms)[int(rng.integers(len(ctx.acoustics.rooms)))]
    mix = apply_room(mix, ctx.acoustics.rooms[room], rng)
    snr = float(rng.uniform(*ctx.acoustics.snr_db))
    mix, events = add_background(mix, pick_background(actual, ctx, rng), snr, ctx, rng)
    mix = add_noise_floor(mix, 45.0, rng)
    codec = ctx.acoustics.codecs[int(rng.integers(len(ctx.acoustics.codecs)))]
    mix, impl = apply_codec(mix, codec)
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix * (0.9 / peak)).astype(np.float32)
    attacks: list[Attack] = []
    if cloned:
        index, target, generator = cloned
        attacks.append(atk.clone_attack(segments[index], target, generator))
    if attack == "env_mismatch":
        attacks.append(atk.env_attack(len(mix) / TARGET_SR))
    if attack == "replay":
        index = int(attack_rng.integers(len(segments)))
        mix = atk.replay_segment(mix, segments[index], attack_rng, TARGET_SR)
        segments[index] = segments[index].model_copy(
            update={"bona_fide": False, "generator": "replay"}
        )
        attacks.append(atk.replay_attack(segments[index]))
    used = {s.generator for s in segments if s.generator}
    heldout = set(ctx.generators.names("heldout"))
    clip = Clip(
        id=scene_id,
        path=f"data/generated/audio/{scene_id}.flac",
        source="generated",
        split=split,
        duration=len(mix) / TARGET_SR,
        languages=sorted({t.lang for t in turns}),
        segments=segments,
        events=events,
        attacks=attacks,
        meta={
            "scenario": script.scenario,
            "script_id": script.id,
            "claimed_setting": claimed,
            "actual_setting": actual,
            "codec": codec,
            "codec_impl": impl,
            "snr_db": round(snr, 1),
            "room": room,
            "seed": seed,
            "generator_set": "heldout" if used & heldout else "seen",
        },
    )
    if attack == "splice" and donor is not None:
        mix, clip = atk.splice_attack(
            mix, clip, donor[0], donor[1], attack_rng, TARGET_SR
        )
        clip.meta["donor_id"] = donor[1].id
    return mix, clip


def corpus_card(clips: list[Clip]) -> str:
    hours: Counter = Counter()
    speakers: set[str] = set()
    for clip in clips:
        for lang in clip.languages:
            hours[lang] += clip.duration / 3600
        speakers |= {s.speaker for s in clip.segments or [] if s.speaker}
    scenarios = Counter(c.meta["scenario"] for c in clips)
    attacks = Counter(a.type for c in clips for a in c.attacks or [])
    gens = Counter(s.generator for c in clips for s in c.segments or [] if s.generator)
    splits = Counter(c.split for c in clips)
    total = sum(c.duration for c in clips) / 3600
    lines = ["# Corpus card", "", f"Total hours: {total:.2f}", f"Clips: {len(clips)}"]
    lines += [f"Distinct speakers: {len(speakers)}", ""]
    for title, counts in (
        ("Clips per split", splits),
        ("Scenarios", scenarios),
        ("Attacks", attacks),
        ("Generators (segments)", gens),
    ):
        lines += [f"## {title}", ""] + [
            f"- {k}: {v}" for k, v in sorted(counts.items())
        ]
        lines.append("")
    lines += ["## Hours per language", ""]
    lines += [f"- {k}: {v:.2f}" for k, v in sorted(hours.items())]
    return "\n".join(lines) + "\n"


def save_clip(audio: np.ndarray, clip: Clip, out_dir: Path) -> None:
    path = out_dir / Path(clip.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, TARGET_SR)


def build_corpus(
    scripts: list[Script],
    ctx: Context,
    out_dir: Path,
    hours: float,
    attack_rate: float,
    seed: int,
) -> list[Clip]:
    rng = np.random.default_rng(seed)
    clips: list[Clip] = []
    cache: dict[str, list[tuple[np.ndarray, Clip]]] = {}
    seconds = 0.0
    for index, script in enumerate(scripts):
        if seconds >= hours * 3600:
            break
        split = script_split(script.id, seed)
        scene_seed = seed * 100003 + index
        scene_id = f"gen_{index:06d}"
        audio, clip = build_scene(script, split, ctx, scene_id, scene_seed)
        _keep(clips, cache, audio, clip, out_dir, split)
        seconds += clip.duration
        if rng.random() >= attack_rate:
            continue
        kind = atk.ATTACK_TYPES[int(rng.integers(len(atk.ATTACK_TYPES)))]
        donor = _pick_donor(cache, split, clip.id, rng) if kind == "splice" else None
        if kind == "splice" and donor is None:
            continue
        variant_id = f"{scene_id}_{kind}"
        a_audio, a_clip = build_scene(
            script, split, ctx, variant_id, scene_seed, kind, donor
        )
        if not a_clip.attacks:
            continue
        a_clip.meta["pair_id"] = scene_id
        clip.meta["pair_id"] = variant_id
        _keep(clips, cache, a_audio, a_clip, out_dir, split, remember=False)
        seconds += a_clip.duration
    return clips


def _keep(clips, cache, audio, clip, out_dir, split, remember=True) -> None:
    save_clip(audio, clip, out_dir)
    clips.append(clip)
    if remember:
        cache.setdefault(split, []).append((audio, clip))


def _pick_donor(cache, split, current_id, rng):
    options = [item for item in cache.get(split, []) if item[1].id != current_id]
    if not options:
        return None
    return options[int(rng.integers(len(options)))]


def write_outputs(clips: list[Clip], manifest_dir: Path, card_path: Path) -> None:
    for split in ("train", "val", "test"):
        part = [c for c in clips if c.split == split]
        write_manifest(manifest_dir / f"generated_{split}.jsonl", part)
    for kind in atk.ATTACK_TYPES:
        for subset in ("seen", "heldout"):
            chosen = _attack_suite(clips, kind, subset)
            name = f"attack_{kind}_{subset}.jsonl"
            write_manifest(manifest_dir / name, chosen)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(corpus_card(clips), encoding="utf-8")


def _attack_suite(clips: list[Clip], kind: str, subset: str) -> list[Clip]:
    test = [c for c in clips if c.split == "test"]
    by_id = {c.id: c for c in test}
    suite = []
    for clip in test:
        types = {a.type for a in clip.attacks or []}
        if kind in types and clip.meta["generator_set"] == subset:
            suite.append(clip)
            pair = by_id.get(clip.meta.get("pair_id", ""))
            if pair and pair not in suite:
                suite.append(pair)
    return suite
