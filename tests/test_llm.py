import pytest

from echo.common.llm import LLMClient, LLMConfig, LLMError, ProviderConfig


def make_config(tmp_path, retries: int = 2) -> LLMConfig:
    providers = [
        ProviderConfig(name="a", base_url="http://a", model="m"),
        ProviderConfig(name="b", base_url="http://b", model="m"),
    ]
    return LLMConfig(
        providers=providers,
        fallback_order=["a", "b"],
        cache_dir=str(tmp_path / "cache"),
        max_retries=retries,
    )


def ok(text: str):
    return 200, {"choices": [{"message": {"content": text}}]}


def test_forced_429_falls_back_to_next_provider(tmp_path):
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(url)
        return (429, {}) if "http://a" in url else ok("from b")

    delays = []
    client = LLMClient(make_config(tmp_path), transport, delays.append)
    assert client.chat([{"role": "user", "content": "hi"}]) == "from b"
    assert calls.count("http://a/chat/completions") == 3
    assert delays == [1.0, 2.0]


def test_cache_avoids_second_call(tmp_path):
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(url)
        return ok("cached")

    client = LLMClient(make_config(tmp_path), transport, lambda s: None)
    messages = [{"role": "user", "content": "same"}]
    assert client.chat(messages) == "cached"
    assert client.chat(messages) == "cached"
    assert len(calls) == 1


def test_all_providers_failing_raises(tmp_path):
    def transport(url, headers, payload, timeout):
        return 500, {}

    client = LLMClient(make_config(tmp_path), transport, lambda s: None)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "x"}])
