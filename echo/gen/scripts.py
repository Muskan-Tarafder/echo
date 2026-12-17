import hashlib
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, model_validator

from echo.common.llm import LLMClient
from echo.data.convert.base import split_for
from echo.gen.config import Scenario, ScenarioFile


class Turn(BaseModel):
    speaker: str
    lang: str
    text: str
    emotion: str


class Script(BaseModel):
    id: str = ""
    scenario: str
    setting: str
    mix: list[str]
    speakers: list[str]
    turns: list[Turn]

    @model_validator(mode="after")
    def check(self) -> "Script":
        if len(self.speakers) < 2:
            raise ValueError("a script needs at least two speakers")
        for turn in self.turns:
            if turn.speaker not in self.speakers:
                raise ValueError(f"unknown speaker {turn.speaker}")
            if turn.lang not in self.mix:
                raise ValueError(f"language {turn.lang} not in mix")
            if not turn.text.strip():
                raise ValueError("empty turn text")
        return self

    def fingerprint(self) -> str:
        text = "|".join(t.text for t in self.turns)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def build_prompt(
    name: str,
    scenario: Scenario,
    mix: list[str],
    emotions: list[str],
    n_speakers: int,
    n_turns: int,
    variation: int,
) -> list[dict]:
    schema = (
        '{"setting": str, "speakers": [str], '
        '"turns": [{"speaker": str, "lang": str, "text": str, "emotion": str}]}'
    )
    rules = (
        f"Scenario: {name}, {scenario.description}.\n"
        f"Allowed settings: {', '.join(scenario.settings)}.\n"
        f"Speakers: exactly {n_speakers}, named S1, S2, ...\n"
        f"Turns: exactly {n_turns}.\n"
        f"Allowed turn languages (lang): {', '.join(mix)}. "
        "hi-en means Hindi and English mixed in one sentence, in Roman or "
        "native script as people really write it; ta-en likewise for Tamil.\n"
        f"Allowed emotions: {', '.join(emotions)}.\n"
        f"Variation number: {variation}. Make the content different each time.\n"
        f"Reply with JSON only, shaped as {schema}."
    )
    return [
        {"role": "system", "content": "You write realistic fictional dialogues."},
        {"role": "user", "content": rules},
    ]


def parse_reply(reply: str, name: str, mix: list[str]) -> Script:
    text = reply.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.index("{") :]
    data = json.loads(text)
    return Script(
        scenario=name,
        setting=data["setting"],
        mix=mix,
        speakers=data["speakers"],
        turns=data["turns"],
    )


def generate_scripts(
    client: LLMClient, config: ScenarioFile, count: int, seed: int, retries: int = 2
) -> list[Script]:
    rng = np.random.default_rng(seed)
    names = sorted(config.scenarios)
    scripts: dict[str, Script] = {}
    for index in range(count):
        name = names[index % len(names)]
        scenario = config.scenarios[name]
        mix = config.language_mixes[int(rng.integers(len(config.language_mixes)))]
        n_speakers = int(rng.integers(scenario.speakers[0], scenario.speakers[1] + 1))
        n_turns = int(rng.integers(scenario.turns[0], scenario.turns[1] + 1))
        script = _one_script(
            client, config, name, mix, n_speakers, n_turns, index, retries
        )
        if script is None or script.setting not in scenario.settings:
            continue
        script.id = f"script_{script.fingerprint()}"
        scripts.setdefault(script.id, script)
    return list(scripts.values())


def _one_script(
    client: LLMClient,
    config: ScenarioFile,
    name: str,
    mix: list[str],
    n_speakers: int,
    n_turns: int,
    variation: int,
    retries: int,
) -> Script | None:
    scenario = config.scenarios[name]
    for attempt in range(retries + 1):
        messages = build_prompt(
            name,
            scenario,
            mix,
            config.emotions,
            n_speakers,
            n_turns,
            variation + attempt * 100000,
        )
        reply = client.chat(messages, temperature=0.9)
        try:
            script = parse_reply(reply, name, mix)
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        bad_emotion = any(t.emotion not in config.emotions for t in script.turns)
        if not bad_emotion:
            return script
    return None


def script_split(script_id: str, seed: int = 0) -> str:
    return split_for(script_id, seed)


def write_scripts(path: str | Path, scripts: list[Script]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        for script in scripts:
            handle.write(script.model_dump_json() + "\n")


def read_scripts(path: str | Path) -> list[Script]:
    with open(path, encoding="utf-8") as handle:
        return [Script.model_validate_json(line) for line in handle if line.strip()]
