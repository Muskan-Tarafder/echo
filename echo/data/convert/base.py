import hashlib
from pathlib import Path


def split_for(key: str, seed: int = 0, val: float = 0.1, test: float = 0.1) -> str:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    fraction = int(digest[:8], 16) / 0xFFFFFFFF
    if fraction < test:
        return "test"
    if fraction < test + val:
        return "val"
    return "train"


def relative_path(path: Path, data_root: Path) -> str:
    try:
        return str(path.relative_to(data_root))
    except ValueError:
        return str(path)
