"""Focused tests for SDP and SIP header parsing helpers."""

from app.sip_async.sdp import parse_sdp
from app.sip_async.sip_protocol import SIPMessage, SIPMessageType, SIPMethod

SDP = """v=0
o=alice 123456 654321 IN IP4 192.0.2.10
s=Test Call
c=IN IP4 192.0.2.20
t=10 20
m=audio 10000 RTP/AVP 0 8 101
c=IN IP4 192.0.2.30
a=rtpmap:0 PCMU/8000
a=rtpmap:8 PCMA/8000
a=sendonly
"""

SIP_DATA = (
    b"INVITE sip:bob@127.0.0.1 SIP/2.0\r\n"
    b"Via: SIP/2.0/UDP 192.0.2.1:5060;branch=z9hG4bK123;rport\r\n"
    b'From: "Alice" <sip:alice@atlanta.com>;tag=from-tag\r\n'
    b"To: <sip:bob@biloxi.com>\r\n"
    b"Call-ID: call-1\r\n"
    b"CSeq: 42 INVITE\r\n"
    b"Contact: <sip:alice@192.0.2.1:5060>\r\n"
    b"Content-Type: application/sdp\r\n"
    b"Content-Length: 0\r\n"
    b"\r\n"
)


def test_parse_sdp_parses_all_represented_fields() -> None:
    session = parse_sdp(SDP)

    assert session.version == 0
    assert session.origin_username == "alice"
    assert session.session_id == 123456
    assert session.session_version == 654321
    assert session.network_type == "IN"
    assert session.address_type == "IP4"
    assert session.address == "192.0.2.10"
    assert session.session_name == "Test Call"
    assert session.connection == "IN IP4 192.0.2.20"
    assert (session.time_start, session.time_stop) == (10, 20)

    assert len(session.media) == 1
    media = session.media[0]
    assert (media.media_type, media.port, media.proto) == ("audio", 10000, "RTP/AVP")
    assert media.formats == [0, 8, 101]
    assert media.connection == "IN IP4 192.0.2.30"
    assert media.rtpmap == {0: "PCMU/8000", 8: "PCMA/8000"}
    assert media.direction == "sendonly"


def test_parse_sdp_skips_malformed_lines() -> None:
    session = parse_sdp("v=not-an-int\no=- bad\nm=audio notaport RTP/AVP 0\na=rtpmap:x PCMU/8000\n")

    assert session.version == 0
    assert session.session_id == 0
    assert session.media == []


def test_sip_message_parses_headers_into_typed_values() -> None:
    msg = SIPMessage(raw=SIP_DATA, remote_addr=("192.0.2.1", 5060))

    assert msg.message_type == SIPMessageType.REQUEST
    assert msg.method == SIPMethod.INVITE
    assert msg.method_name == "INVITE"
    assert msg.request_uri == "sip:bob@127.0.0.1"
    assert msg.headers["Via"][0] == {
        "type": "SIP/2.0/UDP",
        "address": ("192.0.2.1", "5060"),
        "branch": "z9hG4bK123",
    }
    assert msg.headers["From"] == {
        "raw": '"Alice" <sip:alice@atlanta.com>',
        "tag": "from-tag",
        "address": "alice@atlanta.com",
        "number": "alice",
        "host": "atlanta.com",
        "display_name": "Alice",
    }
    assert msg.headers["To"]["address"] == "bob@biloxi.com"
    assert msg.headers["Call-ID"] == "call-1"
    assert msg.headers["CSeq"] == {"number": 42, "method": "INVITE"}
    assert msg.headers["Contact"] == "alice@192.0.2.1:5060"
    assert msg.headers["Content-Type"] == "application/sdp"
    assert msg.headers["Content-Length"] == 0


def test_sip_message_contact_without_angle_brackets() -> None:
    data = b"BYE sip:bob@127.0.0.1 SIP/2.0\r\nContact: sip:alice@127.0.0.1\r\nContent-Length: 0\r\n\r\n"
    msg = SIPMessage(raw=data)

    assert msg.method == SIPMethod.BYE
    assert msg.headers["Contact"] == "alice@127.0.0.1"
