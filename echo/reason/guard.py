import re

from echo.common.config import load_yaml
from echo.reason.facts import NUMBER, allowed_numbers, number_is_supported
from echo.scene.schema import Scene

LANGUAGE_NAMES = {"hindi": "hi", "english": "en", "tamil": "ta", "telugu": "te"}
SPEAKER = re.compile(r"\bS\d+\b")
CODE_SWITCH = re.compile(r"\b(?:hi|ta|te)-en\b")
EVENT_CLASSES = list(load_yaml("configs/events.yaml")["classes"])


def scene_languages(scene: Scene) -> set[str]:
    langs: set[str] = set()
    for segment in scene.segments:
        if segment.lang:
            langs.add(segment.lang)
            langs |= set(segment.lang.split("-"))
    return langs


def check_text(text: str, scene: Scene) -> list[str]:
    problems = []
    speakers = {s.speaker for s in scene.segments if s.speaker}
    for name in set(SPEAKER.findall(text)):
        if name not in speakers:
            problems.append(f"speaker {name} is not in the scene")
    langs = scene_languages(scene)
    lowered = text.lower()
    for name, code in LANGUAGE_NAMES.items():
        if re.search(rf"\b{name}\b", lowered) and code not in langs:
            problems.append(f"language {name} is not in the scene")
    for tag in set(CODE_SWITCH.findall(lowered)):
        if tag not in langs:
            problems.append(f"language {tag} is not in the scene")
    heard = {e for s in scene.segments for e in s.events}
    for label in EVENT_CLASSES:
        spaced = label.replace("_", " ")
        if re.search(rf"\b({label}|{spaced})\b", lowered) and label not in heard:
            problems.append(f"sound {label} is not in the scene")
    stripped = SPEAKER.sub(" ", text)
    allowed = allowed_numbers(scene)
    for raw in set(NUMBER.findall(stripped)):
        if not number_is_supported(raw, allowed):
            problems.append(f"number {raw} is not in the scene")
    return sorted(problems)


def check_cites(cites: list[int], scene: Scene, required: bool = True) -> list[str]:
    problems = [
        f"segment {c} does not exist" for c in cites if not 0 <= c < len(scene.segments)
    ]
    if required and scene.segments and not cites:
        problems.append("no segment is cited")
    return problems


def check(text: str, cites: list[int], scene: Scene, required: bool = True):
    return check_cites(cites, scene, required) + check_text(text, scene)
