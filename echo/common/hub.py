from pathlib import Path


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def push_folder(
    local_dir: str | Path, repo_id: str, repo_type: str = "dataset"
) -> None:
    api = _api()
    api.create_repo(repo_id, repo_type=repo_type, exist_ok=True)
    api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type=repo_type)


def pull_folder(
    repo_id: str, local_dir: str | Path, repo_type: str = "dataset"
) -> Path:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=repo_id, repo_type=repo_type, local_dir=str(local_dir)
    )
    return Path(path)


def push_checkpoint(path: str | Path, repo_id: str, name: str) -> None:
    api = _api()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=name,
        repo_id=repo_id,
        repo_type="model",
    )
