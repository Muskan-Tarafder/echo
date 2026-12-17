import json

from pydantic import BaseModel

from echo.anomaly.types import Candidate
from echo.common.config import load_config
from echo.common.llm import LLMClient
from echo.scene.schema import Scene


class SettingRule(BaseModel):
    keywords: list[str]
    expect: list[str]
    clash: list[str]


class EnvRules(BaseModel):
    settings: dict[str, SettingRule]


def load_rules(path: str = "configs/env_rules.yaml") -> EnvRules:
    return load_config(path, EnvRules)


def claim_from_keywords(text: str, rules: EnvRules) -> str | None:
    lowered = text.lower()
    counts = {
        name: sum(lowered.count(word.lower()) for word in rule.keywords)
        for name, rule in rules.settings.items()
    }
    best = max(counts, key=lambda name: counts[name])
    return best if counts[best] > 0 else None


def claim_from_llm(text: str, rules: EnvRules, client: LLMClient) -> str | None:
    options = ", ".join(rules.settings)
    prompt = (
        f"Choose where this conversation takes place from: {options}, or none.\n"
        f'Reply with JSON only: {{"setting": "<one option or none>"}}.\n\n{text}'
    )
    try:
        reply = client.chat([{"role": "user", "content": prompt}], temperature=0)
        answer = json.loads(reply)["setting"]
    except (ValueError, KeyError, TypeError):
        return None
    return answer if answer in rules.settings else None


def env_candidates(
    scene: Scene, rules: EnvRules, client: LLMClient | None = None
) -> list[Candidate]:
    text = " ".join(s.text or "" for s in scene.segments)
    claimed = claim_from_keywords(text, rules)
    if claimed is None and client is not None:
        claimed = claim_from_llm(text, rules, client)
    if claimed is None or not scene.segments:
        return []
    rule = rules.settings[claimed]
    heard = {label for s in scene.segments for label in s.events}
    if not heard:
        return []
    clashing = heard & set(rule.clash)
    signals = {
        "clash_share": len(clashing) / len(heard),
        "expected_missing": float(not heard & set(rule.expect)),
    }
    end = max(s.t[1] for s in scene.segments)
    return [
        Candidate("env_mismatch", (0.0, end), list(range(len(scene.segments))), signals)
    ]
