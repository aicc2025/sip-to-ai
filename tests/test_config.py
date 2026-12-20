"""Configuration loading and validation tests."""

import pytest

from app.config import load_config


def test_load_config_only_reads_provided_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables on os.environ do not leak into an explicit mapping."""
    monkeypatch.setenv("AI_VENDOR", "grok")
    monkeypatch.setenv("SIP_PORT", "9999")

    cfg = load_config({})

    assert cfg.ai.vendor == "openai"
    assert cfg.sip.port == 5060


def test_unknown_ai_vendor_fails_fast() -> None:
    """Unknown AI_VENDOR values raise instead of silently falling back to mock."""
    with pytest.raises(ValueError, match="AI_VENDOR"):
        load_config({"AI_VENDOR": "mock"})


def test_ai_vendor_is_case_insensitive() -> None:
    """Valid AI_VENDOR values are normalized to their canonical lowercase form."""
    assert load_config({"AI_VENDOR": "DeepGram"}).ai.vendor == "deepgram"


def test_invalid_integer_env_names_the_variable() -> None:
    """An invalid integer gives a clear error naming the variable."""
    with pytest.raises(ValueError, match="SIP_PORT"):
        load_config({"SIP_PORT": "not-a-port"})


def test_invalid_sip_transport_fails_fast() -> None:
    """SIP_TRANSPORT_TYPE must be udp or tcp."""
    with pytest.raises(ValueError, match="SIP_TRANSPORT_TYPE"):
        load_config({"SIP_TRANSPORT_TYPE": "tls"})


def test_invalid_log_format_fails_fast() -> None:
    """LOG_FORMAT must be json or text."""
    with pytest.raises(ValueError, match="LOG_FORMAT"):
        load_config({"LOG_FORMAT": "yaml"})


def test_whitespace_and_case_are_normalized_for_choices() -> None:
    """Whitespace/case in choice env vars still resolves to a valid value."""
    cfg = load_config({"LOG_FORMAT": " TEXT ", "SPEAK_PROVIDER": "60DB"})

    assert cfg.system.log_format == "text"
    assert cfg.ai.speak_provider == "60db"
