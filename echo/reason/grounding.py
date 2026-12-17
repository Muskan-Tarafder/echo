import csv
import random
from pathlib import Path

from echo.reason import guard
from echo.reason.facts import scene_text
from echo.reason.reasoner import Reasoner
from echo.scene.schema import Scene

COLUMNS = [
    "clip_id",
    "alert_id",
    "alert_type",
    "source",
    "guard_ok",
    "rationale",
    "scene_facts",
    "fully_supported",
]


def sample_alerts(scenes: list[Scene], count: int, seed: int):
    pairs = [(scene, alert) for scene in scenes for alert in scene.alerts]
    random.Random(seed).shuffle(pairs)
    return pairs[:count]


def build_rows(
    scenes: list[Scene], reasoner: Reasoner, count: int = 100, seed: int = 0
) -> list[dict]:
    rows = []
    for scene, alert in sample_alerts(scenes, count, seed):
        result = reasoner.explain(scene, alert)
        text, cites = result.output.rationale, result.output.cites
        rows.append(
            {
                "clip_id": scene.clip_id,
                "alert_id": alert.id,
                "alert_type": alert.type,
                "source": result.source,
                "guard_ok": not guard.check(text, cites, scene),
                "rationale": text,
                "scene_facts": scene_text(scene),
                "fully_supported": "",
            }
        )
    return rows


def write_sheet(rows: list[dict], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def grounded_share(path: str | Path) -> float:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["fully_supported"]]
    if not rows:
        return 0.0
    return sum(r["fully_supported"].lower() in {"y", "yes", "1"} for r in rows) / len(
        rows
    )
