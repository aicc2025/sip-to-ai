"""Shared WebSocket lifecycle base for AI duplex clients."""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Coroutine
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection

from app.ai.duplex_base import AiDuplexBase, AiEvent, AiEventType


class WebSocketDuplexClient(AiDuplexBase, ABC):
    """Base for WebSocket AI clients with shared queue/lifecycle behavior.

    Owns the WebSocket handle, audio/event queues, stop event and reader task.
    Subclasses implement the vendor handshake (connect/send_pcm16_8k) and
    protocol message dispatch; binary or reconnecting protocols may override
    the reader and close hooks.
    """

    OPEN_TIMEOUT_SEC = 10.0
    PING_TIMEOUT_SEC = 5.0
    RECONNECT_DELAY_SEC = 1.0
    # Gemini keeps receiving across socket swaps, so a b"" sentinel from an
    # earlier socket must not end receive_chunks().
    _skip_stale_audio_markers = False

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 20) -> None:
        super().__init__(sample_rate=sample_rate, frame_ms=frame_ms)
        self._ws: ClientConnection | None = None
        self._stop_event = asyncio.Event()
        self._reader_task: asyncio.Task[None] | None = None

    @abstractmethod
    async def connect(self) -> None:
        """Connect to the AI service and complete the vendor handshake."""
        ...

    @abstractmethod
    async def send_pcm16_8k(self, frame_20ms: bytes) -> None:
        """Convert and send a 20 ms PCM16 @ 8 kHz frame to the AI service."""
        ...

    async def _message_handler(self) -> None:
        """Read JSON text frames from the current socket and dispatch them."""
        if not self._ws:
            return

        while not self._stop_event.is_set():
            try:
                message = await self._ws.recv()
                self._mark_received()
                await self._process_message(json.loads(message))
            except websockets.exceptions.ConnectionClosed:
                self._logger.warning("WebSocket connection closed")
                self._connected = False
                self._stop_event.set()
                self._emit_event(AiEvent(type=AiEventType.DISCONNECTED, timestamp=time.time()))
                self._audio_queue.put_nowait(b"")
                break
            except Exception as e:
                self._logger.error("Message handler error", error=str(e))

    async def _process_message(self, data: dict[str, Any]) -> None:
        """Dispatch one parsed JSON server event (vendor subclasses override)."""
        raise NotImplementedError

    def _start_reader(self, coro: Coroutine[Any, Any, None], name: str) -> asyncio.Task[None]:
        """Start and remember a background reader task."""
        self._reader_task = asyncio.create_task(coro, name=name)
        return self._reader_task

    async def _cancel_task(self, task: asyncio.Task[None] | None) -> None:
        """Cancel a background task and wait for it to finish."""
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            self._logger.debug("Background task cancelled")

    async def _cancel_reader(self) -> None:
        """Cancel the current reader task, if any."""
        task = self._reader_task
        self._reader_task = None
        await self._cancel_task(task)

    async def _open_websocket(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        ping_interval: float | None = 20.0,
    ) -> ClientConnection:
        """Open a WebSocket directly (never auto-detect env proxies)."""
        async with asyncio.timeout(self.OPEN_TIMEOUT_SEC):
            return await websockets.connect(
                url,
                additional_headers=headers,
                open_timeout=self.OPEN_TIMEOUT_SEC,
                proxy=None,
                ping_interval=ping_interval,
            )

    async def _close_socket(self) -> None:
        """Close the current socket and clear the handle."""
        ws = self._ws
        self._ws = None
        if ws is not None:
            await ws.close()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        """Send a JSON payload on the current socket."""
        if not self._ws:
            raise ConnectionError("Not connected")
        await self._ws.send(json.dumps(payload))

    async def receive_chunks(self) -> AsyncIterator[bytes]:
        """Iterate over received PCM16 @ 8 kHz audio chunks."""
        while self._connected:
            try:
                chunk = await self._audio_queue.get()
            except Exception as e:
                self._logger.error("Audio stream error", error=str(e))
                break
            if chunk == b"":
                if not self._connected:
                    break
                if self._skip_stale_audio_markers:
                    continue
            yield chunk

    async def events(self) -> AsyncIterator[AiEvent]:
        """Iterate over AI events."""
        while self._connected:
            try:
                event = await self._event_queue.get()
            except Exception as e:
                self._logger.error("Event stream error", error=str(e))
                break
            yield event

    async def update_session(self, config: dict[str, Any]) -> None:
        """Send a generic Realtime session.update message."""
        if not self._connected or not self._ws:
            raise ConnectionError("Not connected")
        await self._send_json({"type": "session.update", "session": config})
        self._logger.info("Session updated")

    async def ping(self) -> bool:
        """Check connection health with a WebSocket ping."""
        if not self._connected or not self._ws:
            return False
        try:
            pong_waiter = await self._ws.ping()
            await asyncio.wait_for(pong_waiter, timeout=self.PING_TIMEOUT_SEC)
            return True
        except Exception:
            return False

    async def reconnect(self) -> None:
        """Close and reconnect to the service."""
        await self.close()
        await asyncio.sleep(self.RECONNECT_DELAY_SEC)
        await self.connect()

    async def close(self) -> None:
        """Close the WebSocket, cancel the reader and wake receive_chunks()."""
        if not self._connected and self._ws is None:
            return
        self._connected = False
        self._stop_event.set()
        self._audio_queue.put_nowait(b"")
        await self._cancel_reader()
        await self._close_socket()
        self._logger.info("Disconnected")
