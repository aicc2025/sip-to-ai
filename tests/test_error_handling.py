"""Error-boundary tests: task failures propagate and malformed input is isolated."""

import asyncio

import pytest

from app.ai.deepgram_agent import DeepgramAgentClient
from app.ai.sixtydb_tts import SixtyDBTTSClient
from app.sip_async.audio_bridge import RTPAudioBridge
from app.sip_async.rtp_session import RTPPacket, RTPProtocol, RTPSession


class _FailingRTP:
    def clear_tx_queue(self) -> int:
        return 0

    async def receive_frame(self, timeout: float) -> bytes | None:
        raise RuntimeError("rtp receive failed")

    async def send_audio(self, pcm_data: bytes) -> None:
        await asyncio.sleep(3600)


class _StubAdapter:
    def add_downlink_clear_listener(self, listener) -> None:
        pass

    def on_rx_pcm16_8k(self, frame: bytes) -> None:
        pass

    async def get_downlink_audio(self) -> bytes:
        await asyncio.Event().wait()
        return b""


async def test_audio_bridge_propagates_task_failure() -> None:
    bridge = RTPAudioBridge(_FailingRTP(), _StubAdapter())  # type: ignore[arg-type]

    with pytest.raises(ExceptionGroup) as excinfo:
        await bridge.run()

    assert any(isinstance(exc, RuntimeError) for exc in excinfo.value.exceptions)


async def test_rtp_session_propagates_send_loop_failure(monkeypatch) -> None:
    session = RTPSession(local_port=0, remote_addr=("127.0.0.1", 5004))

    async def fake_start() -> None:
        pass

    async def failing_send_loop() -> None:
        raise RuntimeError("send loop failed")

    async def fake_stop() -> None:
        pass

    monkeypatch.setattr(session, "start", fake_start)
    monkeypatch.setattr(session, "_send_loop", failing_send_loop)
    monkeypatch.setattr(session, "stop", fake_stop)

    with pytest.raises(ExceptionGroup) as excinfo:
        await session.run()

    assert any(isinstance(exc, RuntimeError) for exc in excinfo.value.exceptions)


def test_rtp_protocol_propagates_unexpected_processing_error(monkeypatch) -> None:
    session = RTPSession(local_port=0, remote_addr=("127.0.0.1", 5004))
    protocol = RTPProtocol(session)

    def broken_decode(payload: bytes, payload_type: int) -> bytes:
        raise RuntimeError("codec bug")

    monkeypatch.setattr(session.codec, "decode", broken_decode)
    packet = RTPPacket.build(payload=b"\xff" * 160, seq=1, timestamp=0, ssrc=1, pt=0)

    with pytest.raises(RuntimeError, match="codec bug"):
        protocol.datagram_received(packet, ("127.0.0.1", 5004))
    assert session.invalid_packets == 0


async def test_deepgram_send_failure_propagates_connection_error() -> None:
    class _ClosedWS:
        async def send(self, message: object) -> None:
            raise ConnectionError("closed")

    client = DeepgramAgentClient(api_key="dg")
    client._ws = _ClosedWS()  # type: ignore[assignment]
    client._settings_ready.set()
    client._received_first_audio = True
    client._agent_speaking = False

    with pytest.raises(ConnectionError, match="Send audio failed"):
        await client.send_pcm16_8k(b"\x00" * 320)


async def test_deepgram_receive_error_ends_stream() -> None:
    class _BrokenWS:
        def __aiter__(self) -> "_BrokenWS":
            return self

        async def __anext__(self) -> object:
            raise RuntimeError("receive boom")

    client = DeepgramAgentClient(api_key="dg")
    client._ws = _BrokenWS()  # type: ignore[assignment]
    client._connected = True

    await client._receive_messages()

    assert client._connected is False
    assert client._audio_queue.get_nowait() == b""
    assert client._event_queue.qsize() == 2


async def test_sixtydb_receive_error_marks_disconnected() -> None:
    class _BrokenWS:
        def __aiter__(self) -> "_BrokenWS":
            return self

        async def __anext__(self) -> object:
            raise RuntimeError("receive boom")

    client = SixtyDBTTSClient(api_key="k")
    client._ws = _BrokenWS()  # type: ignore[assignment]
    client._connected = True

    await client._receive_messages()

    assert client._connected is False
