"""Tests for the vendor client factory in app.main."""

import pytest

from app.ai.deepgram_agent import DeepgramAgentClient
from app.ai.gemini_live import GeminiLiveClient
from app.ai.grok_voice import GrokVoiceClient
from app.ai.openai_realtime import OpenAIRealtimeClient
from app.config import load_config
from app.main import create_ai_client


@pytest.mark.parametrize(
    ("vendor", "extra_env", "expected_type"),
    [
        ("openai", {"OPENAI_API_KEY": "sk-test"}, OpenAIRealtimeClient),
        ("gemini", {"GEMINI_API_KEY": "gem-test"}, GeminiLiveClient),
        ("grok", {"XAI_API_KEY": "xai-test"}, GrokVoiceClient),
    ],
)
def test_create_ai_client_selects_vendor_builder(vendor, extra_env, expected_type) -> None:
    config = load_config({"AI_VENDOR": vendor, **extra_env})

    client = create_ai_client(config)

    assert isinstance(client, expected_type)


def test_create_ai_client_builds_deepgram_client(tmp_path) -> None:
    prompt = tmp_path / "prompt.yaml"
    prompt.write_text("instructions: Be brief.\ngreeting: Hello\n")

    config = load_config(
        {
            "AI_VENDOR": "deepgram",
            "DEEPGRAM_API_KEY": "dg-test",
            "AGENT_PROMPT_FILE": str(prompt),
        }
    )

    client = create_ai_client(config)

    assert isinstance(client, DeepgramAgentClient)
    assert client._greeting == "Hello"


@pytest.mark.parametrize(
    ("vendor", "extra_env", "message"),
    [
        ("openai", {"OPENAI_API_KEY": ""}, "OpenAI API key not configured"),
        ("gemini", {"GEMINI_API_KEY": ""}, "Gemini API key not configured"),
        ("grok", {"XAI_API_KEY": ""}, "Grok API key not configured"),
        ("deepgram", {"DEEPGRAM_API_KEY": ""}, "Deepgram API key not configured"),
    ],
)
def test_create_ai_client_requires_api_key(vendor, extra_env, message) -> None:
    config = load_config({"AI_VENDOR": vendor, **extra_env})

    with pytest.raises(ValueError, match=message):
        create_ai_client(config)
