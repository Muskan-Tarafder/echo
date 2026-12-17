import csv

from echo.data.convert import run_converter
from echo.data.events import event_classes
from echo.data.schema import write_manifest


def test_event_map_has_about_thirty_classes():
    assert 28 <= len(event_classes()) <= 36


def test_esc50_keeps_only_mapped_classes(tmp_path, make_wav):
    root = tmp_path / "esc"
    (root / "meta").mkdir(parents=True)
    for name in ("1-a.wav", "2-b.wav"):
        make_wav(f"esc/audio/{name[:-4]}", seconds=5.0)
    rows = [
        {"filename": "1-a.wav", "fold": "5", "category": "rain"},
        {"filename": "2-b.wav", "fold": "1", "category": "dog"},
    ]
    rows[1]["category"] = "no_such_class"
    with open(root / "meta" / "esc50.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "fold", "category"])
        writer.writeheader()
        writer.writerows(rows)
    clips = list(run_converter("esc50", root, data_root=tmp_path))
    assert len(clips) == 1
    assert clips[0].events[0].label == "rain"
    assert clips[0].split == "test"
    assert clips[0].path == "esc/audio/1-a.wav"


def test_crema_d_filename_gives_emotion_and_speaker(tmp_path, make_wav):
    make_wav("cd/1001_DFA_ANG_XX", seconds=2.0)
    clips = list(run_converter("crema_d", tmp_path / "cd", data_root=tmp_path))
    segment = clips[0].segments[0]
    assert segment.emotion == "angry"
    assert segment.speaker == "cremad_1001"
    assert segment.bona_fide is True


def test_asvspoof_marks_spoofs_with_generator(tmp_path, make_wav):
    root = tmp_path / "asv"
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    lines = {"train": "LA_0079 LA_T_1 - A01 spoof\nLA_0080 LA_T_2 - - bonafide\n"}
    for part in ("train", "dev", "eval"):
        (protocols / f"ASVspoof2019.LA.cm.{part}.trl.txt").write_text(
            lines.get(part, "")
        )
    for utt in ("LA_T_1", "LA_T_2"):
        make_wav(f"asv/ASVspoof2019_LA_train/flac/{utt}", seconds=2.0, ext="flac")
    clips = {c.id: c for c in run_converter("asvspoof2019", root, data_root=tmp_path)}
    spoof = clips["asv19_LA_T_1"].segments[0]
    real = clips["asv19_LA_T_2"].segments[0]
    assert spoof.bona_fide is False and spoof.generator == "A01"
    assert real.bona_fide is True and real.generator is None
    assert clips["asv19_LA_T_1"].split == "train"


def test_converted_manifest_is_valid_jsonl(tmp_path, make_wav):
    make_wav("cd/1001_DFA_HAP_XX", seconds=2.0)
    clips = run_converter("crema_d", tmp_path / "cd", data_root=tmp_path)
    assert write_manifest(tmp_path / "out.jsonl", clips) == 1
