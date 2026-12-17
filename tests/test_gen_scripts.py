import json

import pytest

from echo.common.llm import LLMClient, LLMConfig, ProviderConfig
from echo.gen.config import load_scenarios, load_settings
from echo.gen.scripts import Script, generate_scripts, parse_reply


def fake_client(tmp_path, reply_for):
    config = LLMConfig(
        providers=[ProviderConfig(name="a", base_url="http://a", model="m")],
        fallback_order=["a"],
        cache_dir=str(tmp_path / "cache"),
    )

    def transport(url, headers, payload, timeout):
        text = reply_for(payload["messages"][1]["content"])
        return 200, {"choices": [{"message": {"content": text}}]}

    return LLMClient(config, transport, lambda s: None)


def good_reply(content: str) -> str:
    scenario = content.split("Scenario: ")[1].split(",")[0]
    config = load_scenarios()
    setting = config.scenarios[scenario].settings[0]
    lang = content.split("(lang): ")[1].split(".")[0].split(", ")[0]
    variation = content.split("Variation number: ")[1].split(".")[0]
    turns = [
        {
            "speaker": "S1",
            "lang": lang,
            "text": f"line {variation} a",
            "emotion": "neutral",
        },
        {
            "speaker": "S2",
            "lang": lang,
            "text": f"line {variation} b",
            "emotion": "angry",
        },
    ]
    return json.dumps({"setting": setting, "speakers": ["S1", "S2"], "turns": turns})


def test_every_scenario_setting_exists():
    scenarios = load_scenarios()
    settings = load_settings().settings
    for scenario in scenarios.scenarios.values():
        assert set(scenario.settings) <= set(settings)


def test_generate_scripts_validates_and_assigns_ids(tmp_path):
    client = fake_client(tmp_path, good_reply)
    scripts = generate_scripts(client, load_scenarios(), count=6, seed=1)
    assert len(scripts) == 6
    assert all(s.id.startswith("script_") for s in scripts)
    assert len({s.id for s in scripts}) == 6


def test_duplicates_are_removed(tmp_path):
    reply = json.dumps(
        {
            "setting": "office",
            "speakers": ["S1", "S2"],
            "turns": [
                {"speaker": "S1", "lang": "en", "text": "same", "emotion": "neutral"}
            ],
        }
    )
    config = load_scenarios()
    config.language_mixes = [["en"]]
    client = fake_client(tmp_path, lambda content: reply)
    scripts = generate_scripts(client, config, count=6, seed=1)
    assert len(scripts) == 1


def test_bad_json_is_skipped_after_retries(tmp_path):
    client = fake_client(tmp_path, lambda content: "not json")
    assert generate_scripts(client, load_scenarios(), count=2, seed=1) == []


def test_fenced_json_is_parsed():
    body = {
        "setting": "office",
        "speakers": ["S1", "S2"],
        "turns": [{"speaker": "S1", "lang": "en", "text": "hi", "emotion": "neutral"}],
    }
    script = parse_reply("```json\n" + json.dumps(body) + "\n```", "help_desk", ["en"])
    assert script.turns[0].text == "hi"


def test_turn_with_unknown_language_is_rejected():
    turn = {"speaker": "S1", "lang": "fr", "text": "x", "emotion": "neutral"}
    with pytest.raises(ValueError):
        Script(
            scenario="a", setting="b", mix=["en"], speakers=["S1", "S2"], turns=[turn]
        )
