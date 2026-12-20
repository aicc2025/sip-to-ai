"""xAI Grok Voice realtime API adapter.

Patterned on OpenAIRealtimeClient. The Grok Voice realtime protocol mirrors
OpenAI Realtime almost 1:1 (event names, handshake, audio buffer model), and
natively supports G.711 mu-law @ 8kHz so no resampling is needed.

Audio Flow:
- Input:  PCM16 @ 8kHz -> G.711 mu-law @ 8kHz -> Grok
- Output: Grok -> G.711 mu-law @ 8kHz -> PCM16 @ 8kHz

Endpoint: wss://api.x.ai/v1/realtime?model=<model>
Auth:     Authorization: Bearer <XAI_API_KEY>
"""

import asyncio
import base64
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from app.ai.duplex_base import AiEvent, AiEventType, describe_error
from app.ai.websocket_client import WebSocketDuplexClient
from app.utils.codec import Codec


class GrokVoiceClient(WebSocketDuplexClient):
    """xAI Grok Voice realtime API client."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "grok-voice-3.0",
        voice: str = "eve",
        instructions: str = "You are a helpful assistant.",
        greeting: str | None = None,
        ws_endpoint: str = "wss://api.x.ai/v1/realtime",
    ) -> None:
        """Initialize Grok Voice client.

        Args:
            api_key: xAI API key (falls back to XAI_API_KEY env var).
            model: Grok voice model (e.g. grok-voice-3.0).
            voice: Built-in voice (eve, ara, leo, rex, sal) or custom 8-char id.
            instructions: System prompt for the agent.
            greeting: Optional greeting played when the call connects.
            ws_endpoint: WebSocket endpoint (overridable for testing).
        """
        self._sip_sample_rate = 8000
        self._grok_sample_rate = 8000

        super().__init__(sample_rate=self._sip_sample_rate, frame_ms=20)

        self._api_key = api_key or os.getenv("XAI_API_KEY")
        if not self._api_key:
            raise ValueError("Grok API key not provided")

        self._model = model
        self._voice = voice
        self._instructions = instructions
        self._greeting = greeting
        self._ws_url = ws_endpoint

        self._session_created_event = asyncio.Event()
        self._session_updated_event = asyncio.Event()

        self._audio_frames_sent = 0
        self._audio_chunks_received = 0

        self._event_handlers: dict[str, Callable[[dict[str, Any]], Awaitable[None]]] = {
            "session.created": self._handle_session_created,
            "conversation.created": self._handle_session_created,
            "ping": self._handle_ping,
            "session.updated": self._handle_session_updated,
            "input_audio_buffer.speech_started": self._handle_speech_started,
            "input_audio_buffer.speech_stopped": self._handle_speech_stopped,
            "conversation.item.input_audio_transcription.completed": self._handle_transcript_completed,
            "response.output_audio.delta": self._handle_audio_delta,
            "response.output_audio_transcript.delta": self._handle_ai_transcript,
            "response.output_audio_transcript.done": self._handle_ai_transcript,
            "response.done": self._handle_response_done,
            "error": self._handle_error,
        }

    async def send_pcm16_8k(self, frame_20ms: bytes) -> None:
        """Send PCM16 @ 8kHz audio frame to Grok.

        Converts PCM16 -> G.711 mu-law @ 8kHz before sending.

        Args:
            frame_20ms: PCM16 audio frame @ 8kHz (320 bytes).
        """
        if not self._connected or not self._ws:
            raise ConnectionError("Not connected")

        if len(frame_20ms) != 320:
            raise ValueError(f"Expected 320 bytes PCM16 @ 8kHz, got {len(frame_20ms)}")

        g711_ulaw = Codec.pcm16_to_ulaw(frame_20ms)

        message = {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(g711_ulaw).decode("utf-8"),
        }
        await self._ws.send(json.dumps(message))

        self._audio_frames_sent += 1
        if self._audio_frames_sent % 50 == 0:
            self._logger.info("📤 Sent audio frames to Grok", frames=self._audio_frames_sent)

    async def _process_message(self, data: dict[str, Any]) -> None:
        """Dispatch a single Grok server event."""
        msg_type = data.get("type")
        self._logger.debug("Received Grok event", msg_type=msg_type)
        handler = self._event_handlers.get(msg_type) if isinstance(msg_type, str) else None
        if handler is None:
            self._logger.debug("Unhandled Grok event", msg_type=msg_type, data=data)
            return
        await handler(data)

    async def _handle_session_created(self, data: dict[str, Any]) -> None:
        # xAI's live realtime API emits conversation.created as the ready signal;
        # accept session.created too so future protocol updates need no change.
        self._session_created_event.set()
        self._emit_event(
            AiEvent(
                type=AiEventType.CONNECTED,
                data=data.get("session") or data.get("conversation"),
                timestamp=time.time(),
            )
        )

    async def _handle_ping(self, data: dict[str, Any]) -> None:
        # Application-level keepalive from xAI server; no response needed.
        self._logger.debug("Grok ping")

    async def _handle_session_updated(self, data: dict[str, Any]) -> None:
        self._session_updated_event.set()
        self._emit_event(
            AiEvent(
                type=AiEventType.SESSION_UPDATED,
                data=data.get("session", {}),
                timestamp=time.time(),
            )
        )

    async def _handle_speech_started(self, data: dict[str, Any]) -> None:
        self._emit_event(
            AiEvent(type=AiEventType.TRANSCRIPT_PARTIAL, data={"event": "speech_started"}, timestamp=time.time())
        )

    async def _handle_speech_stopped(self, data: dict[str, Any]) -> None:
        self._emit_event(
            AiEvent(type=AiEventType.TRANSCRIPT_PARTIAL, data={"event": "speech_stopped"}, timestamp=time.time())
        )

    async def _handle_transcript_completed(self, data: dict[str, Any]) -> None:
        transcript = data.get("transcript")
        self._logger.info("✅ User transcript", text=transcript)
        self._emit_event(
            AiEvent(
                type=AiEventType.TRANSCRIPT_FINAL,
                data={"text": transcript},
                timestamp=time.time(),
            )
        )

    async def _handle_audio_delta(self, data: dict[str, Any]) -> None:
        audio_b64 = data.get("delta")
        if not audio_b64:
            return
        ulaw = base64.b64decode(audio_b64)
        pcm16 = Codec.ulaw_to_pcm16(ulaw)
        self._queue_audio(pcm16)
        self._audio_chunks_received += 1
        if self._audio_chunks_received % 10 == 0:
            self._logger.info(
                "📢 Received audio chunks",
                chunks=self._audio_chunks_received,
                ulaw_bytes=len(ulaw),
                pcm16_bytes=len(pcm16),
            )

    async def _handle_ai_transcript(self, data: dict[str, Any]) -> None:
        self._logger.info("🤖 AI transcript", **{k: data.get(k) for k in ("delta", "transcript") if k in data})

    async def _handle_response_done(self, data: dict[str, Any]) -> None:
        self._logger.debug("Grok response.done")

    async def _handle_error(self, data: dict[str, Any]) -> None:
        err = data.get("error", {})
        self._emit_event(
            AiEvent(
                type=AiEventType.ERROR,
                error=err.get("message"),
                timestamp=time.time(),
            )
        )
        self._logger.error("Grok error", error=err)

    async def _configure_session(self) -> None:
        """Send the initial session.update payload.

        Schema verified against https://docs.x.ai/voice-realtime.ws.json on
        2026-05-04: audio is at session.audio.{input,output}.format.{type,rate};
        type "audio/pcmu" is G.711 μ-law; system prompt field is "instructions"
        (NOT "system_prompt"). Default rate is 24000 — explicit 8000 is required
        for telephony.
        """
        if not self._ws:
            return

        config = {
            "type": "session.update",
            "session": {
                "model": self._model,
                "voice": self._voice,
                "instructions": self._instructions,
                "audio": {
                    "input": {"format": {"type": "audio/pcmu", "rate": 8000}},
                    "output": {"format": {"type": "audio/pcmu", "rate": 8000}},
                },
                "turn_detection": {"type": "server_vad"},
            },
        }
        self._logger.info(
            "Configuring Grok session",
            model=self._model,
            voice=self._voice,
            has_greeting=self._greeting is not None,
            instructions_length=len(self._instructions),
        )
        await self._ws.send(json.dumps(config))

    async def _send_greeting(self) -> None:
        """Send greeting response.create after session.updated."""
        if not self._ws or not self._greeting:
            return

        # xAI's RealtimeClientEvent schema requires metadata.client_event_id on
        # response.create. Without it the server returns "invalid_event" and the
        # greeting never plays. uuid4 is sufficient — the value just needs to be
        # unique per request for client-side correlation.
        message = {
            "type": "response.create",
            "response": {
                "instructions": self._greeting,
                "conversation": "none",
                "output_modalities": ["audio"],
                "metadata": {
                    "client_event_id": str(uuid.uuid4()),
                    "response_purpose": "greeting",
                },
            },
        }
        await self._ws.send(json.dumps(message))
        self._logger.info("Greeting request sent", greeting_preview=self._greeting[:50])

    async def connect(self) -> None:
        """Connect to Grok Voice WebSocket and complete the handshake."""
        if self._connected:
            return

        try:
            self._ws = await self._open_websocket(
                f"{self._ws_url}?model={self._model}",
                headers={"Authorization": f"Bearer {self._api_key}"},
            )

            self._connected = True
            self._stop_event.clear()
            self._session_created_event.clear()
            self._session_updated_event.clear()

            self._start_reader(self._message_handler(), "grok-message-handler")

            self._logger.info("Waiting for session.created from Grok...")
            async with asyncio.timeout(5.0):
                await self._session_created_event.wait()

            self._logger.info("Configuring Grok session...")
            await self._configure_session()

            self._logger.info("Waiting for session.updated from Grok...")
            async with asyncio.timeout(5.0):
                await self._session_updated_event.wait()

            if self._greeting:
                await self._send_greeting()

            self._logger.info("Grok Voice connected", model=self._model, voice=self._voice)

        except Exception as e:
            self._connected = False
            raise ConnectionError(f"Failed to connect to {self._ws_url}: {describe_error(e)}") from e
