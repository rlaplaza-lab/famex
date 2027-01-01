"""Tests for shared HTTPS helpers."""

from __future__ import annotations

import datetime
import email.utils
import socket
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from requests.structures import CaseInsensitiveDict

from famex.core.exceptions import DownloadError
from famex.io.http import (
    USER_AGENT,
    _connect_pinned_public_socket,
    _parse_retry_after_seconds,
    _PinnedPublicHTTPSAdapter,
    create_session,
    get_with_retries,
    redact_url_for_display,
    validate_https_public_url,
)


class _StubResponse:
    """Parameterized response stub supporting headers, streaming chunks, and mid-stream errors."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunks: tuple[bytes | str, ...] = (),
        error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = CaseInsensitiveDict(headers or {})
        self._chunks = chunks
        self._error = error
        self.consumed = 0
        self.closed = False
        self._content: bytes = b""

    def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes | str]:
        _ = chunk_size
        for chunk in self._chunks:
            self.consumed += 1
            yield chunk
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self.closed = True


def test_create_session_sets_user_agent_and_pinned_adapter() -> None:
    session = create_session()
    try:
        assert session.headers["User-Agent"] == USER_AGENT
        assert isinstance(session.get_adapter("https://example.com"), _PinnedPublicHTTPSAdapter)
    finally:
        session.close()


def test_get_with_retries_transient_status_and_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("famex.io.http.time.sleep", sleeps.append)

    r1 = _StubResponse(status_code=503, headers={"RETRY-AFTER": "120"})
    r2 = _StubResponse(status_code=200, chunks=(b"ok",))
    session = MagicMock()
    session.get.side_effect = [r1, r2]

    result = get_with_retries("https://example.com/x", session=session, retry_delays=(1.0,))
    assert result.status_code == 200
    assert result._content == b"ok"
    assert sleeps == [60.0]
    assert r1.closed is True
    assert session.get.call_args.kwargs["allow_redirects"] is False

    # Final 5xx raises HTTP status (not stale transport error).
    r503 = _StubResponse(status_code=503)
    session2 = MagicMock()
    session2.get.side_effect = [requests.ConnectionError("transient"), r503]
    with pytest.raises(DownloadError, match="HTTP 503 after retries"):
        get_with_retries("https://example.com/x", session=session2, retry_delays=(0.0,))
    assert r503.closed is True

    # Exhausted transport error raises DownloadError.
    session3 = MagicMock()
    session3.get.side_effect = requests.ConnectionError("down")
    with pytest.raises(DownloadError, match="Failed to GET"):
        get_with_retries("https://example.com/x", session=session3, retry_delays=(0.0,))


def test_get_with_retries_enforces_max_bytes_and_mid_stream_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)
    session = MagicMock()

    # Chunk-by-chunk cap stops early and closes response.
    oversized = _StubResponse(chunks=(b"a" * 64,) * 10)
    session.get.return_value = oversized
    with pytest.raises(DownloadError, match="exceeds maximum allowed size"):
        get_with_retries("https://example.com/big", session=session, max_bytes=100)
    assert oversized.closed is True
    assert oversized.consumed == 2

    # UTF-8 multi-byte string chunks count encoded byte length.
    utf8_resp = _StubResponse(chunks=("é" * 4,))
    session.get.return_value = utf8_resp
    with pytest.raises(DownloadError, match="exceeds maximum allowed size"):
        get_with_retries("https://example.com/utf8", session=session, max_bytes=6)
    assert utf8_resp.closed is True

    # Oversized Content-Length rejected before iterating chunks.
    header_big = _StubResponse(headers={"content-Length": "2048"}, chunks=(b"payload",))
    session.get.return_value = header_big
    with pytest.raises(DownloadError, match="exceeds maximum allowed size of 512 bytes"):
        get_with_retries("https://example.com/huge", session=session, max_bytes=512)
    assert header_big.closed is True
    assert header_big.consumed == 0

    with pytest.raises(ValueError, match="max_bytes must be positive"):
        get_with_retries("https://example.com/x", session=session, max_bytes=0)

    # Mid-stream RequestException closes first response and retries cleanly.
    first = _StubResponse(
        chunks=(b"partial",),
        error=requests.exceptions.ChunkedEncodingError("reset"),
    )
    second = _StubResponse(chunks=(b"complete",))
    session.get.side_effect = [first, second]
    result = get_with_retries(
        "https://example.com/stream", session=session, retry_delays=(0.0,), max_bytes=1024
    )
    assert first.closed is True
    assert result._content == b"complete"


def test_get_with_retries_closes_owned_session(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[MagicMock] = []

    def _fake_create_session() -> MagicMock:
        sess = MagicMock()
        sess.get.return_value = _StubResponse(chunks=(b"ok",))
        created.append(sess)
        return sess

    monkeypatch.setattr("famex.io.http.create_session", _fake_create_session)
    resp = get_with_retries("https://example.com/ok", session=None)
    assert resp.status_code == 200
    assert len(created) == 1
    created[0].close.assert_called_once()


def test_redact_url_for_display() -> None:
    assert (
        redact_url_for_display("https://user:secret@example.com:8443/path?token=xyz#frag")
        == "https://example.com:8443/path"
    )
    assert redact_url_for_display("https://[2001:db8::1]/x?k=v") == "https://[2001:db8::1]/x"
    assert redact_url_for_display("https://example.com:99999/x") == "<invalid-url>"
    assert redact_url_for_display("https://example.com:abc/x") == "<invalid-url>"
    assert redact_url_for_display(None) == "<invalid-url>"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/plain",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://",
        "not-a-url",
        "https://127.0.0.1/secret",
        "https://localhost/secret",
        "https://foo.localhost/secret",
        "https://localhost./secret",
        "https://10.0.0.1/secret",
        "https://172.16.0.1/secret",
        "https://192.168.1.1/secret",
        "https://169.254.169.254/latest/meta-data/",
        "https://2130706433/secret",
        "https://2852039166/secret",
        "https://0x7f000001/secret",
        "https://0x7f.0.0.1/secret",
        "https://0177.0.0.1/secret",
        "https://127.1/secret",
        "https://08.0.0.1/secret",
        "https://[::1]/secret",
        "https://[::]/secret",
        "https://[::ffff:127.0.0.1]/secret",
        "https://[::ffff:169.254.169.254]/secret",
        "https://[fe80::1]/secret",
        "https://[fc00::1]/secret",
        "https://[fd00::1]/secret",
        "https://user:supersecret@example.com/secret",
        "https://example.com:99999/secret",
    ],
)
def test_validate_https_public_url_blocks_ssrf_and_redacts_secrets(bad_url: str) -> None:
    with pytest.raises(DownloadError, match="Refusing|Malformed") as exc_info:
        validate_https_public_url(bad_url, context_label="PubChem")
    assert "supersecret" not in str(exc_info.value)


def test_parse_retry_after_seconds_numeric_and_http_date() -> None:
    assert _parse_retry_after_seconds("5") == pytest.approx(5.0)
    assert _parse_retry_after_seconds("0") is None
    assert _parse_retry_after_seconds("-3") is None
    assert _parse_retry_after_seconds("") is None
    assert _parse_retry_after_seconds("not-a-date") is None

    future = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=30)
    http_date = email.utils.format_datetime(future, usegmt=True)
    parsed = _parse_retry_after_seconds(http_date)
    assert parsed is not None
    assert 15.0 < parsed <= 35.0


def test_dns_rebinding_rejected_on_real_session_and_socket_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _rebind_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        _ = (host, port, args, kwargs)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    monkeypatch.setattr("famex.io.http.socket.getaddrinfo", _rebind_getaddrinfo)
    session = create_session()
    try:
        with pytest.raises(DownloadError, match="non-public IP"):
            get_with_retries("https://rebind.example.com/data", session=session)
    finally:
        session.close()
    assert calls >= 1

    dummy_conn = MagicMock(host="rebind.example.com", _dns_host="rebind.example.com", port=443)
    with pytest.raises(DownloadError, match="non-public IP"):
        _connect_pinned_public_socket(dummy_conn)


def test_https_redirects_enforce_shared_deadline_and_block_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = MagicMock()
    session.get.return_value = _StubResponse(
        status_code=302, headers={"Location": "http://example.com/a"}
    )
    with pytest.raises(DownloadError, match="non-HTTPS redirect"):
        get_with_retries(
            "https://example.com/start",
            allow_redirects=True,
            max_bytes=1024,
            context_label="PubChem",
            session=session,
        )

    # Cross-host redirect strips Authorization header; missing Location raises.
    r_hop = _StubResponse(status_code=302, headers={"location": "https://other.example.org/final"})
    r_ok = _StubResponse(status_code=200, chunks=(b"done",))
    session_redir = MagicMock()
    session_redir.get.side_effect = [r_hop, r_ok]
    resp = get_with_retries(
        "https://example.com/start", allow_redirects=True, max_bytes=1024, session=session_redir
    )
    assert resp._content == b"done"
    redir_headers = session_redir.get.call_args_list[1].kwargs["headers"]
    assert redir_headers["Authorization"] is None
    assert redir_headers["Proxy-Authorization"] is None
    assert redir_headers["Cookie"] is None
    assert session_redir.get.call_args_list[1].kwargs["auth"] is not None

    # Real requests.Session cross-origin redirect must not leak origin-A cookies to origin B.
    real_sess = create_session()
    real_sess.cookies.set("secret_tok", "abc", domain="a.example.com")
    seen_cookie_headers: list[str | None] = []
    responses = [
        _StubResponse(status_code=302, headers={"Location": "https://b.example.org/final"}),
        _StubResponse(status_code=200, chunks=(b"ok",)),
    ]

    def _fake_send(prep: Any, **_kw: Any) -> Any:
        seen_cookie_headers.append(prep.headers.get("Cookie"))
        return responses.pop(0)

    monkeypatch.setattr(real_sess, "send", _fake_send)
    try:
        out = get_with_retries(
            "https://a.example.com/start",
            allow_redirects=True,
            max_bytes=1024,
            session=real_sess,
        )
        assert out._content == b"ok"
    finally:
        real_sess.close()
    assert seen_cookie_headers[0] is not None and "secret_tok=abc" in seen_cookie_headers[0]
    assert seen_cookie_headers[1] is None

    # max_total_seconds enables stream=True even when allow_redirects=False and max_bytes=None.
    session_stream = MagicMock()
    session_stream.get.return_value = _StubResponse(status_code=200, chunks=(b"ok",))
    get_with_retries(
        "https://example.com/ok", session=session_stream, max_bytes=None, max_total_seconds=10.0
    )
    assert session_stream.get.call_args.kwargs["stream"] is True

    now = [100.0]

    def _advancing_monotonic() -> float:
        now[0] += 6.0
        return now[0]

    monkeypatch.setattr("famex.io.http.time.monotonic", _advancing_monotonic)
    session2 = MagicMock()
    session2.get.return_value = _StubResponse(
        status_code=302, headers={"Location": "https://example.com/next"}
    )
    with pytest.raises(DownloadError, match="Timed out"):
        get_with_retries(
            "https://example.com/start",
            allow_redirects=True,
            max_bytes=1024,
            context_label="PubChem",
            session=session2,
            max_total_seconds=10.0,
        )

    for bad_kw in ({"timeout": float("nan")}, {"max_total_seconds": float("nan")}):
        with pytest.raises(ValueError, match="finite"):
            get_with_retries("https://example.com/ok", session=session2, **bad_kw)


def test_ipv6_transition_ssrf_and_unpinned_session_rejected() -> None:
    import ipaddress
    from unittest.mock import patch

    import requests

    from famex.io.http import _is_non_public_ip

    for raw in (
        "64:ff9b::127.0.0.1",
        "2002:7f00:0001::1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
    ):
        assert _is_non_public_ip(ipaddress.ip_address(raw)) is True

    plain_session = requests.Session()
    try:
        with (
            patch(
                "famex.io.http.socket.getaddrinfo",
                return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
            ),
            pytest.raises(DownloadError, match="create_session"),
        ):
            get_with_retries("https://example.com/ok", session=plain_session)
    finally:
        plain_session.close()


def test_real_session_pinned_adapter_body_materialization_and_redirect_stripping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real requests.Session + pinned adapter guard, real Response bodies, and per-hop headers."""
    import io

    import requests

    from famex.io.http import _PinnedPublicHTTPSAdapter

    recorded: list[tuple[str, dict[str, str]]] = []

    def _make_resp(
        status: int, body: bytes, *, headers: dict[str, str] | None = None
    ) -> requests.Response:
        resp = requests.Response()
        resp.status_code = status
        resp.headers.update(headers or {})
        resp.raw = io.BytesIO(body)
        return resp

    class _StubPinnedAdapter(_PinnedPublicHTTPSAdapter):
        def __init__(self, responses: list[requests.Response]) -> None:
            super().__init__()
            self._responses = list(responses)

        def send(self, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
            _ = kwargs
            recorded.append((str(request.url), dict(request.headers)))
            resp = self._responses.pop(0)
            resp.url = str(request.url)
            resp.request = request
            return resp

    monkeypatch.setattr(
        "famex.io.http.socket.getaddrinfo",
        lambda *_a, **_k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "famex-test-agent",
            "Authorization": "Bearer secret-token",
            "Cookie": "sid=secret",
            "X-API-Key": "top-secret",
        }
    )
    session.auth = ("alice", "s3cr3t")
    session.mount(
        "https://",
        _StubPinnedAdapter(
            [
                _make_resp(302, b"", headers={"Location": "https://example.com/same-host"}),
                _make_resp(302, b"", headers={"Location": "https://other.example.org/final"}),
                _make_resp(200, b"payload-bytes"),
                _make_resp(200, b"unbounded-streamed-body"),
            ]
        ),
    )
    try:
        resp = get_with_retries(
            "https://example.com/start",
            allow_redirects=True,
            max_bytes=1024,
            session=session,
        )
        assert isinstance(resp, requests.Response)
        assert resp.content == b"payload-bytes"
        assert resp.text == "payload-bytes"
        assert resp._content_consumed is True

        # Same-host hops execute session.auth (Basic); cross-host hop drops auth/cookie/custom headers.
        assert len(recorded) == 3
        assert recorded[0][1]["Authorization"].startswith("Basic ")
        assert recorded[1][1]["Authorization"].startswith("Basic ")
        cross_headers = {k.lower(): v for k, v in recorded[2][1].items()}
        assert "authorization" not in cross_headers
        assert "cookie" not in cross_headers
        assert "x-api-key" not in cross_headers
        assert cross_headers["user-agent"] == "famex-test-agent"
        # Caller's session.auth was not mutated.
        assert session.auth == ("alice", "s3cr3t")

        # Real-body materialization also runs when max_bytes=None with max_total_seconds set.
        resp2 = get_with_retries(
            "https://example.com/unbounded",
            max_bytes=None,
            max_total_seconds=10.0,
            session=session,
        )
        assert resp2.content == b"unbounded-streamed-body"
        assert resp2._content_consumed is True
    finally:
        session.close()


def test_connect_pinned_public_socket_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover public-IP connect success, gaierror, timeout, OSError, and empty-addrinfo paths."""
    from urllib3.exceptions import ConnectTimeoutError, NameResolutionError, NewConnectionError

    conn = MagicMock(
        host="example.com",
        _dns_host="example.com",
        port=443,
        socket_options=[],
        timeout=5.0,
        source_address=("0.0.0.0", 0),
    )
    pub_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    # socket.gaierror -> NameResolutionError
    monkeypatch.setattr(
        "famex.io.http._resolve_public_addrinfos",
        lambda *_a: (_ for _ in ()).throw(socket.gaierror(-2, "no DNS")),
    )
    with pytest.raises(NameResolutionError, match="example.com"):
        _connect_pinned_public_socket(conn)

    # Empty addrinfo list -> NewConnectionError
    monkeypatch.setattr("famex.io.http._resolve_public_addrinfos", lambda *_a: [])
    with pytest.raises(NewConnectionError, match="No valid public addresses"):
        _connect_pinned_public_socket(conn)

    # Happy path: socket options, timeout, source_address bind, and connect
    created: list[MagicMock] = []

    def _make_sock(*_args: Any) -> MagicMock:
        s = MagicMock()
        created.append(s)
        return s

    monkeypatch.setattr("famex.io.http._resolve_public_addrinfos", lambda *_a: pub_info)
    monkeypatch.setattr("famex.io.http.socket.socket", _make_sock)
    sock = _connect_pinned_public_socket(conn)
    assert sock is created[-1]
    sock.settimeout.assert_called_once_with(5.0)
    sock.bind.assert_called_once_with(("0.0.0.0", 0))
    sock.connect.assert_called_once_with(("93.184.216.34", 443))
    sock.close.assert_not_called()

    # TimeoutError closes socket and raises ConnectTimeoutError
    def _timeout_sock(*_args: Any) -> MagicMock:
        s = MagicMock()
        s.connect.side_effect = TimeoutError("timed out")
        created.append(s)
        return s

    monkeypatch.setattr("famex.io.http.socket.socket", _timeout_sock)
    with pytest.raises(ConnectTimeoutError, match="timed out"):
        _connect_pinned_public_socket(conn)
    created[-1].close.assert_called_once()

    # OSError closes socket and raises NewConnectionError
    def _oserr_sock(*_args: Any) -> MagicMock:
        s = MagicMock()
        s.connect.side_effect = OSError("refused")
        created.append(s)
        return s

    monkeypatch.setattr("famex.io.http.socket.socket", _oserr_sock)
    with pytest.raises(NewConnectionError, match="refused"):
        _connect_pinned_public_socket(conn)
    created[-1].close.assert_called_once()
