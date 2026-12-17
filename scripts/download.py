import argparse
import urllib.request
import zipfile
from pathlib import Path

from echo.common.config import load_yaml


def download_url(url: str, target: Path) -> None:
    archive = target / "download.zip"
    if archive.exists():
        print(f"skip: {archive} already present")
        return
    target.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)


def download_hf(repo_id: str, target: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(target))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch a dataset by name")
    parser.add_argument("name")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    entry = load_yaml(args.config)["datasets"][args.name]
    target = args.raw_dir / args.name
    if target.exists() and any(target.iterdir()):
        print(f"skip: {target} already has files")
        return
    if entry["kind"] == "url":
        download_url(entry["location"], target)
    elif entry["kind"] == "hf":
        download_hf(entry["location"], target)
    else:
        print(f"manual download: {entry['location']}")
        print(f"put the files in {target}")


if __name__ == "__main__":
    main()
