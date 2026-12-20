"""Configuration module for SIP-to-AI bridge."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    """Read a boolean env var (true/false/1/0/yes/no, case-insensitive)."""
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    raise ValueError(f"{name} must be true/false/1/0/yes/no, got: {raw!r}")


def _optional_number[N: (int, float)](env: Mapping[str, str], name: str, cast: Callable[[str], N]) -> N | None:
    """Read an optional numeric env var; unset/blank -> None (setting not sent)."""
    raw = env.get(name, "").strip()
    if not raw:
        return None
    try:
        return cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got: {raw!r}") from None


@dataclass(frozen=True)
class AudioConfig:
    """Configurable buffer limits for SIP ↔ AI audio streaming.

    Fixed telephony format parameters (8 kHz, 20 ms frames) are defined once in
    AudioConstants; AI clients handle their own format conversions internally.
    """

    uplink_buf_frames: int = 100
    downlink_buf_frames: int = 200


@dataclass(frozen=True)
class AIConfig:
    """AI service configuration.

    Note: VAD, barge-in, and turn-taking are handled by AI services (OpenAI/Deepgram/Gemini).
    No client-side configuration needed.
    """

    vendor: Literal["openai", "deepgram", "gemini", "grok"] = "openai"

    # Agent Prompt Configuration (shared across vendors)
    # NOTE: Path can be relative (resolved from project root) or absolute
    agent_prompt_file: str = ""  # REQUIRED: Path to YAML file with agent prompts (greeting + instructions)

    # OpenAI Configuration
    openai_api_key: str = ""
    openai_project: str = ""
    openai_organization: str = ""
    openai_ws_endpoint: str = "wss://api.openai.com/v1/realtime"
    openai_model: str = "gpt-realtime-2.1"
    openai_voice: str = "marin"  # Empty: omit voice and use the server default
    # "pcmu": G.711 μ-law @ 8kHz passthrough (OpenAI default)
    # "pcm16": PCM16 @ 24kHz with resampling (Realtime-compatible gateways such as cascade)
    openai_audio_format: Literal["pcmu", "pcm16"] = "pcmu"
    # "near_field" | "far_field" | "none" (sends null; required by gateways that reject noise reduction)
    openai_noise_reduction: Literal["near_field", "far_field", "none"] = "near_field"

    # Deepgram Configuration
    deepgram_api_key: str = ""
    deepgram_listen_model: str = "flux-general-en"  # STT model (flux-general-en, or legacy nova-2/nova-3)
    deepgram_speak_model: str = "flux-kit-en"  # TTS voice (when speak_provider=deepgram)
    deepgram_llm_model: str = "gpt-4o-mini"  # LLM model for agent
    # Optional Flux turn-detection / TTS tuning; None = not sent (Deepgram defaults)
    deepgram_eot_threshold: float | None = None
    deepgram_eager_eot_threshold: float | None = None
    deepgram_eot_timeout_ms: int | None = None
    deepgram_speak_speed: float | None = None
    # Let the caller interrupt the agent (Flux only). Disable on speakerphone/no-AEC lines.
    deepgram_barge_in: bool = True

    # Speak provider: who renders the Deepgram agent's voice.
    #   "deepgram" -> built-in Deepgram TTS (default: Flux flux-kit-en)
    #   "60db"     -> Deepgram stays the brain (STT+LLM+turn-taking), 60db is the voice
    speak_provider: Literal["deepgram", "60db"] = "deepgram"

    # 60db Voice (used when speak_provider=60db)
    sixtydb_api_key: str = ""
    sixtydb_voice_id: str = "fbb75ed2-975a-40c7-9e06-38e30524a9a1"  # 60db default voice

    # Gemini Live Configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-live"  # Model with Live API support
    gemini_voice: str = "Puck"  # Voice: Puck, Charon, Kore, Fenrir, Aoede

    # xAI Grok Voice Configuration
    grok_api_key: str = ""
    grok_ws_endpoint: str = "wss://api.x.ai/v1/realtime"
    grok_model: str = "grok-voice-3.0"
    grok_voice: str = "eve"  # Built-in voices: eve (default), ara, leo, rex, sal


@dataclass(frozen=True)
class SIPConfig:
    """SIP endpoint configuration (receive-only mode for incoming calls).

    Listens for incoming SIP INVITE requests only; no registration to a SIP
    server is required. Typically used on an internal network without TLS.
    """

    domain: str = "localhost"  # SIP domain/IP for URI (useful for multi-IP servers)
    transport_type: Literal["udp", "tcp"] = "udp"
    port: int = 5060


@dataclass(frozen=True)
class SystemConfig:
    """System-wide configuration."""

    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    health_check_interval_sec: int = 30
    reconnect_delay_sec: int = 5
    max_reconnect_attempts: int = 3
    ai_connection_timeout_sec: int = 10  # Timeout for AI WebSocket connection


@dataclass(frozen=True)
class Config:
    """Typed application configuration loaded from an environment mapping."""

    audio: AudioConfig
    ai: AIConfig
    sip: SIPConfig
    system: SystemConfig


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    """Read an integer env var, falling back to default when unset/blank."""
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got: {raw!r}") from None


def _env_choice[T: str](env: Mapping[str, str], name: str, default: T, choices: tuple[T, ...]) -> T:
    """Read a case-insensitive enum-like env var and return its canonical value."""
    raw = env.get(name, default).strip().lower()
    for choice in choices:
        if raw == choice.lower():
            return choice
    allowed = ", ".join(repr(choice) for choice in choices)
    raise ValueError(f"{name} must be one of {allowed}, got: {raw!r}")


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """Build a validated Config from env (defaults to os.environ; no side effects)."""
    values: Mapping[str, str] = os.environ if env is None else env

    audio = AudioConfig(
        uplink_buf_frames=_env_int(values, "UPLINK_BUF_FRAMES", 100),
        downlink_buf_frames=_env_int(values, "DOWNLINK_BUF_FRAMES", 200),
    )

    ai = AIConfig(
        vendor=_env_choice(values, "AI_VENDOR", "openai", ("openai", "deepgram", "gemini", "grok")),
        agent_prompt_file=values.get("AGENT_PROMPT_FILE", ""),
        openai_api_key=values.get("OPENAI_API_KEY", ""),
        openai_project=values.get("OPENAI_PROJECT", values.get("OPENAI_PROJECT_ID", "")),
        openai_organization=values.get("OPENAI_ORGANIZATION", values.get("OPENAI_ORG_ID", "")),
        openai_ws_endpoint=values.get("OPENAI_WS_ENDPOINT", "wss://api.openai.com/v1/realtime"),
        openai_model=values.get("OPENAI_MODEL", "gpt-realtime-2.1"),
        openai_voice=values.get("OPENAI_VOICE", "marin"),
        openai_audio_format=_env_choice(values, "OPENAI_AUDIO_FORMAT", "pcmu", ("pcmu", "pcm16")),
        openai_noise_reduction=_env_choice(
            values,
            "OPENAI_NOISE_REDUCTION",
            "near_field",
            ("near_field", "far_field", "none"),
        ),
        deepgram_api_key=values.get("DEEPGRAM_API_KEY", ""),
        deepgram_listen_model=values.get("DEEPGRAM_LISTEN_MODEL", "flux-general-en"),
        deepgram_speak_model=values.get("DEEPGRAM_SPEAK_MODEL", "flux-kit-en"),
        deepgram_llm_model=values.get("DEEPGRAM_LLM_MODEL", "gpt-4o-mini"),
        deepgram_eot_threshold=_optional_number(values, "DEEPGRAM_EOT_THRESHOLD", float),
        deepgram_eager_eot_threshold=_optional_number(values, "DEEPGRAM_EAGER_EOT_THRESHOLD", float),
        deepgram_eot_timeout_ms=_optional_number(values, "DEEPGRAM_EOT_TIMEOUT_MS", int),
        deepgram_speak_speed=_optional_number(values, "DEEPGRAM_SPEAK_SPEED", float),
        deepgram_barge_in=_env_bool(values, "DEEPGRAM_BARGE_IN", True),
        speak_provider=_env_choice(values, "SPEAK_PROVIDER", "deepgram", ("deepgram", "60db")),
        sixtydb_api_key=values.get("SIXTYDB_API_KEY", ""),
        sixtydb_voice_id=values.get("SIXTYDB_VOICE_ID", "fbb75ed2-975a-40c7-9e06-38e30524a9a1"),
        gemini_api_key=values.get("GEMINI_API_KEY", ""),
        gemini_model=values.get("GEMINI_MODEL", "gemini-4-live"),
        gemini_voice=values.get("GEMINI_VOICE", "Puck"),
        grok_api_key=values.get("XAI_API_KEY", ""),
        grok_ws_endpoint=values.get("GROK_WS_ENDPOINT", "wss://api.x.ai/v1/realtime"),
        grok_model=values.get("GROK_MODEL", "grok-voice-3.0"),
        grok_voice=values.get("GROK_VOICE", "eve"),
    )

    sip = SIPConfig(
        domain=values.get("SIP_DOMAIN", "localhost"),
        transport_type=_env_choice(values, "SIP_TRANSPORT_TYPE", "udp", ("udp", "tcp")),
        port=_env_int(values, "SIP_PORT", 5060),
    )

    system = SystemConfig(
        log_level=values.get("LOG_LEVEL", "INFO"),
        log_format=_env_choice(values, "LOG_FORMAT", "json", ("json", "text")),
        health_check_interval_sec=_env_int(values, "HEALTH_CHECK_INTERVAL_SEC", 30),
        reconnect_delay_sec=_env_int(values, "RECONNECT_DELAY_SEC", 5),
        max_reconnect_attempts=_env_int(values, "MAX_RECONNECT_ATTEMPTS", 3),
        ai_connection_timeout_sec=_env_int(values, "AI_CONNECTION_TIMEOUT_SEC", 10),
    )

    return Config(audio=audio, ai=ai, sip=sip, system=system)
