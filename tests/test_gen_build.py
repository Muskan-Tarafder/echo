import numpy as np
import soundfile as sf

from echo.data.schema import Clip, Event, Segment, read_manifest, write_manifest
from echo.gen.build import main
from echo.gen.scripts import Script, Turn, write_scripts

SR = 16000


def write_inputs(root):
    audio_dir = root / "raw"
    audio_dir.mkdir()
    rng = np.random.default_rng(0)
    real, events = [], []
    for split in ("train", "val", "test"):
        for s in range(4):
            for k in range(3):
                name = f"r_{split}_{s}_{k}.wav"
                sf.write(str(audio_dir / name), rng.normal(0, 0.1, SR * 2), SR)
                seg = Segment(
                    start=0,
                    end=2,
                    speaker=f"sp_{split}_{s}",
                    lang="hi",
                    text="namaste",
                    bona_fide=True,
                )
                real.append(
                    Clip(
                        id=name,
                        path=f"raw/{name}",
                        source="cv",
                        split=split,
                        duration=2.0,
                        segments=[seg],
                    )
                )
    for label in ["traffic", "horn", "wind", "footsteps"]:
        name = f"e_{label}.wav"
        sf.write(str(audio_dir / name), rng.normal(0, 0.1, SR * 2), SR)
        events.append(
            Clip(
                id=name,
                path=f"raw/{name}",
                source="esc",
                split="train",
                duration=2.0,
                events=[Event(start=0, end=2, label=label)],
            )
        )
    write_manifest(root / "real.jsonl", real)
    write_manifest(root / "events.jsonl", events)


def write_script_file(root):
    turns = [
        Turn(speaker=f"S{k % 2 + 1}", lang="hi", text=f"baat {k}", emotion="neutral")
        for k in range(6)
    ]
    scripts = [
        Script(
            id=f"script_{i:03d}",
            scenario="field_report",
            setting="street",
            mix=["hi"],
            speakers=["S1", "S2"],
            turns=turns,
        )
        for i in range(30)
    ]
    write_scripts(root / "scripts.jsonl", scripts)


def test_cli_builds_corpus_end_to_end(tmp_path):
    write_inputs(tmp_path)
    write_script_file(tmp_path)
    main(
        [
            "--hours",
            "1",
            "--seed",
            "3",
            "--attack-rate",
            "0.5",
            "--langs",
            "hi",
            "--voices-per-lang",
            "40",
            "--tts",
            "dummy",
            "--scripts",
            str(tmp_path / "scripts.jsonl"),
            "--real-manifests",
            str(tmp_path / "real.jsonl"),
            "--event-manifests",
            str(tmp_path / "events.jsonl"),
            "--data-root",
            str(tmp_path),
            "--manifest-dir",
            str(tmp_path / "manifests"),
            "--card",
            str(tmp_path / "card.md"),
        ]
    )
    train = list(read_manifest(tmp_path / "manifests" / "generated_train.jsonl"))
    assert train
    assert (tmp_path / "manifests" / "voices.jsonl").exists()
    assert (tmp_path / "card.md").read_text().startswith("# Corpus card")
    assert (tmp_path / train[0].path).exists()
