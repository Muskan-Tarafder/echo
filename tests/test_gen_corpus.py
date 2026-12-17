import hashlib
import json

import numpy as np
import pytest

from echo.data.schema import read_manifest
from echo.gen.attacks import cut_points
from echo.gen.config import (
    load_acoustics,
    load_generators,
    load_scenarios,
    load_settings,
)
from echo.gen.corpus import Context, build_corpus, build_scene, write_outputs
from echo.gen.pools import EventPool, RealPool
from echo.gen.scripts import Script, Turn
from echo.gen.tts import dummy_synthesizer
from echo.gen.voices import build_voice_bank, primary_lang

SR = 16000
EVENT_LABELS = ["keyboard", "office_hum", "traffic", "horn", "wind", "footsteps"]


def make_ctx(real_rate: float = 0.5) -> Context:
    generators = load_generators()
    bank = build_voice_bank(generators, ["hi", "en"], 60, seed=2)
    rng = np.random.default_rng(0)
    events = EventPool(
        {
            label: [rng.normal(0, 0.1, SR * 2).astype(np.float32)]
            for label in EVENT_LABELS + ["crowd", "siren", "birds"]
        }
    )
    real_items = {}
    for split in ("train", "val", "test"):
        speakers = {}
        for s in range(6):
            clips = [
                (
                    np.sin(np.arange(SR * 2) * 0.05 * (s + 1)).astype(np.float32) * 0.3,
                    f"real text {s} {k}",
                )
                for k in range(4)
            ]
            speakers[f"real_{split}_{s}"] = clips
        real_items[(split, "hi")] = speakers
    return Context(
        bank=bank,
        synth=dummy_synthesizer(list(generators.generators)),
        generators=generators,
        acoustics=load_acoustics(),
        settings=load_settings(),
        events=events,
        real=RealPool(real_items),
        real_speaker_rate=real_rate,
    )


def make_scripts(count: int) -> list[Script]:
    scripts = []
    for i in range(count):
        turns = [
            Turn(
                speaker=f"S{k % 3 + 1}",
                lang="hi",
                text=f"baat {i} {k}",
                emotion="neutral",
            )
            for k in range(8)
        ]
        scripts.append(
            Script(
                id=f"script_{i:04d}",
                scenario="field_report",
                setting="street",
                mix=["hi"],
                speakers=["S1", "S2", "S3"],
                turns=turns,
            )
        )
    return scripts


def build(tmp_path, count=60, hours=10.0, attack_rate=0.8, seed=7):
    ctx = make_ctx()
    clips = build_corpus(make_scripts(count), ctx, tmp_path, hours, attack_rate, seed)
    return ctx, clips


@pytest.fixture(scope="module")
def attacked(tmp_path_factory):
    return build(tmp_path_factory.mktemp("attacked"), count=300, attack_rate=0.8)


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return build(tmp_path_factory.mktemp("clean"), count=40, attack_rate=0.0)


def test_no_script_or_voice_crosses_splits(attacked):
    _, clips = attacked
    script_splits: dict[str, set[str]] = {}
    voice_splits: dict[str, set[str]] = {}
    for clip in clips:
        script_splits.setdefault(clip.meta["script_id"], set()).add(clip.split)
        for seg in clip.segments:
            voice_splits.setdefault(seg.speaker, set()).add(clip.split)
    assert all(len(v) == 1 for v in script_splits.values())
    assert all(len(v) == 1 for v in voice_splits.values())


def test_heldout_generators_appear_only_in_test(attacked):
    ctx, clips = attacked
    heldout = set(ctx.generators.names("heldout"))
    for clip in clips:
        used = {s.generator for s in clip.segments if s.generator}
        if used & heldout:
            assert clip.split == "test"
    assert any({s.generator for s in c.segments} & heldout for c in clips)


def test_tts_segments_are_never_bona_fide(attacked):
    _, clips = attacked
    for clip in clips:
        for seg in clip.segments:
            if seg.generator:
                assert seg.bona_fide is False
    assert any(s.bona_fide for c in clips for s in c.segments)


def test_corpus_is_reproducible_from_seed(tmp_path):
    def digest(folder):
        _, clips = build(folder, count=15)
        text = json.dumps([c.model_dump() for c in clips], sort_keys=True)
        audio = b"".join(
            (folder / c.path).read_bytes() for c in sorted(clips, key=lambda c: c.id)
        )
        return hashlib.sha256(text.encode() + audio).hexdigest()

    first = digest(tmp_path / "a")
    second = digest(tmp_path / "b")
    assert first == second


def test_every_attack_type_is_logged_with_valid_spans(attacked):
    _, clips = attacked
    seen = {a.type for c in clips for a in c.attacks}
    assert {"clone", "splice", "env_mismatch", "replay"} <= seen
    for clip in clips:
        for attack in clip.attacks:
            assert 0 <= attack.start < attack.end <= clip.duration + 0.05


def test_env_mismatch_background_clashes_with_claim(attacked):
    _, clips = attacked
    attacked = [c for c in clips if any(a.type == "env_mismatch" for a in c.attacks)]
    assert attacked
    clashes = load_settings().clashes
    for clip in attacked:
        assert clip.meta["actual_setting"] in clashes[clip.meta["claimed_setting"]]


def test_clone_attack_targets_a_real_speaker_turn(attacked):
    _, clips = attacked
    cloned = [c for c in clips if any(a.type == "clone" for a in c.attacks)]
    assert cloned
    for clip in cloned:
        attack = next(a for a in clip.attacks if a.type == "clone")
        match = [
            s
            for s in clip.segments
            if abs(s.start - attack.start) < 1e-6 and s.speaker == attack.target_speaker
        ]
        assert match and match[0].bona_fide is False
        assert match[0].generator == attack.generator


def test_splice_inserts_donor_audio_and_shifts_labels(attacked):
    _, clips = attacked
    spliced = [c for c in clips if any(a.type == "splice" for a in c.attacks)]
    assert spliced
    by_id = {c.id: c for c in clips}
    for clip in spliced:
        attack = clip.attacks[0]
        clean = by_id[clip.meta["pair_id"]]
        gained = clip.duration - clean.duration
        assert gained == pytest.approx(attack.end - attack.start, abs=0.5)
        assert len(clip.segments) == len(clean.segments) + 1
        assert clip.meta["donor_id"] != clip.id


def test_splice_cut_points_avoid_speech(clean):
    _, clips = clean
    for clip in clips:
        for point in cut_points(clip.segments):
            assert not any(s.start < point < s.end for s in clip.segments)


def test_clean_scenes_are_labeled_attack_free(clean):
    _, clips = clean
    assert all(c.attacks == [] for c in clips)


def test_events_and_meta_are_recorded(clean):
    _, clips = clean
    clip = clips[0]
    assert clip.events
    assert {"claimed_setting", "codec", "snr_db", "room", "seed"} <= set(clip.meta)


def test_build_scene_uses_scene_seed_for_clean_pair():
    ctx = make_ctx()
    script = make_scripts(1)[0]
    a_audio, a = build_scene(script, "train", ctx, "x", 5)
    b_audio, b = build_scene(script, "train", ctx, "x", 5)
    assert np.array_equal(a_audio, b_audio) and a == b


def test_hours_budget_stops_the_build(tmp_path):
    _, clips = build(tmp_path, count=60, hours=0.01, attack_rate=0.0)
    assert sum(c.duration for c in clips) < 0.01 * 3600 + 120


def test_write_outputs_makes_manifests_and_card(attacked, tmp_path):
    _, clips = attacked
    manifests = tmp_path / "manifests"
    card = tmp_path / "corpus_card.md"
    write_outputs(clips, manifests, card)
    for split in ("train", "val", "test"):
        assert (manifests / f"generated_{split}.jsonl").exists()
    suite = list(read_manifest(manifests / "attack_clone_seen.jsonl")) + list(
        read_manifest(manifests / "attack_clone_heldout.jsonl")
    )
    assert suite and all(c.split == "test" for c in suite)
    text = card.read_text()
    assert "Total hours" in text and "clone" in text


def test_primary_language_of_test_scripts():
    assert all(primary_lang(s.mix) == "hi" for s in make_scripts(3))
    assert load_scenarios().scenarios
