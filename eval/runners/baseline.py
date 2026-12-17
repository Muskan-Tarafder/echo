import argparse
import json
import os
from pathlib import Path

from echo.baseline.config import load_baseline
from echo.baseline.pipeline import BaselinePipeline
from echo.common.audio import TARGET_SR, load_audio
from echo.common.seed import set_seed
from echo.data.schema import Clip, read_manifest
from echo.gen.config import load_settings
from echo.scene.schema import Scene
from eval.report.baseline_metrics import compute_metrics


def load_clips(manifests: list[str], split: str, limit: int) -> list[Clip]:
    clips = [c for m in manifests for c in read_manifest(m) if c.split == split]
    return clips[:limit] if limit else clips


def run_scenes(
    clips: list[Clip], pipeline: BaselinePipeline, data_root: Path, scene_dir: Path
) -> dict[str, Scene]:
    scene_dir.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for clip in clips:
        target = scene_dir / f"{clip.id}.json"
        if target.exists():
            scenes[clip.id] = Scene.model_validate_json(target.read_text())
            continue
        audio = load_audio(data_root / clip.path, TARGET_SR)
        scene = pipeline.run(audio, TARGET_SR, clip.id)
        target.write_text(scene.model_dump_json(), encoding="utf-8")
        scenes[clip.id] = scene
    return scenes


def run_baseline(
    manifests: list[str],
    data_root: Path,
    out_dir: Path,
    pipeline: BaselinePipeline,
    split: str = "test",
    limit: int = 0,
) -> dict:
    clips = load_clips(manifests, split, limit)
    scenes = run_scenes(clips, pipeline, data_root, out_dir / "scenes")
    result = {
        "models": pipeline.config.models,
        "thresholds": pipeline.config.thresholds.model_dump(),
        "split": split,
        "metrics": compute_metrics(clips, scenes),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the off-the-shelf baseline")
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("eval/report"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aasist-repo", default="third_party/aasist")
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args(argv)
    from echo.baseline.models import build_components

    set_seed(0)
    config = load_baseline(args.config)
    token = os.environ.get("HF_TOKEN")
    parts = build_components(config, args.device, token, args.aasist_repo)
    pipeline = BaselinePipeline(parts, config, load_settings())
    result = run_baseline(
        args.manifests, args.data_root, args.out_dir, pipeline, args.split, args.limit
    )
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
