from pathlib import Path

from echo.common.config import load_yaml

DEFAULT_MAP = Path("configs/events.yaml")


def event_classes(path: str | Path = DEFAULT_MAP) -> list[str]:
    return list(load_yaml(path)["classes"])


def esc50_to_event(path: str | Path = DEFAULT_MAP) -> dict[str, str]:
    mapping = {}
    for label, sources in load_yaml(path)["classes"].items():
        for name in sources.get("esc50", []):
            mapping[name] = label
    return mapping
