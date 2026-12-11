"""Tests for shared HTTP helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from famex.core.exceptions import DownloadError
from famex.io.http import USER_AGENT, create_session, get_with_retries


def test_create_session_sets_user_agent() -> None:
    session = create_session()
    try:
        assert session.headers["User-Agent"] == USER_AGENT
    finally:
        session.close()


def test_get_with_retries_retries_transient_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)
    responses = [
        MagicMock(status_code=503),
        MagicMock(status_code=200, content=b"ok"),
    ]
    session = MagicMock()
    session.get.side_effect = responses

    result = get_with_retries("http://example.com/x", session=session)
    assert result.status_code == 200
    assert session.get.call_count == 2


def test_get_with_retries_raises_after_transport_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("down")

    with pytest.raises(DownloadError, match="Failed to GET"):
        get_with_retries("http://example.com/x", session=session, retry_delays=(0.0, 0.0))


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/model.pt",
        "javascript:alert(1)",
        "https://",
        "not-a-url",
    ],
)
def test_get_with_retries_rejects_disallowed_url_schemes(bad_url: str) -> None:
    session = MagicMock()
    with pytest.raises(ValueError, match="Unsupported URL"):
        get_with_retries(bad_url, session=session)
    session.get.assert_not_called()


def test_get_with_retries_defaults_allow_redirects_false() -> None:
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=200, content=b"ok")

    get_with_retries("https://example.com/x", session=session)
    _, kwargs = session.get.call_args
    assert kwargs["allow_redirects"] is False


def test_get_with_retries_enforces_streaming_max_bytes() -> None:
    consumed = 0
    closed = False

    class _StreamingResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536):
            _ = chunk_size
            nonlocal consumed
            for _ in range(10):
                consumed += 1
                yield b"a" * 64

        def close(self) -> None:
            nonlocal closed
            closed = True

    session = MagicMock()
    session.get.return_value = _StreamingResponse()

    with pytest.raises(DownloadError, match="exceeds maximum allowed size"):
        get_with_retries("https://example.com/big", session=session, max_bytes=100)
    assert closed is True
    assert consumed == 2

    with pytest.raises(ValueError, match="max_bytes must be positive"):
        get_with_retries("https://example.com/x", session=session, max_bytes=0)


def test_get_with_retries_retries_mid_stream_request_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)
    closed_first = False

    class _FailingStreamResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536):
            _ = chunk_size
            yield b"partial"
            raise requests.exceptions.ChunkedEncodingError("connection reset mid-stream")

        def close(self) -> None:
            nonlocal closed_first
            closed_first = True

    class _OkStreamResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536):
            _ = chunk_size
            yield b"complete"

        def close(self) -> None:
            pass

    session = MagicMock()
    session.get.side_effect = [_FailingStreamResponse(), _OkStreamResponse()]

    result = get_with_retries(
        "https://example.com/stream", session=session, retry_delays=(0.0,), max_bytes=1024
    )
    assert session.get.call_count == 2
    assert closed_first is True
    assert result._content == b"complete"


def test_get_with_retries_wraps_exhausted_mid_stream_errors_as_download_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)

    class _FailingIterator:
        def __iter__(self):
            return self

        def __next__(self):
            raise requests.ConnectionError("stream dropped")

    class _FailingStreamResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def iter_content(self, chunk_size: int = 65536):
            _ = chunk_size
            return _FailingIterator()

        def close(self) -> None:
            pass

    session = MagicMock()
    session.get.side_effect = [_FailingStreamResponse(), _FailingStreamResponse()]

    with pytest.raises(DownloadError, match="Failed to GET"):
        get_with_retries(
            "https://example.com/stream", session=session, retry_delays=(0.0,), max_bytes=1024
        )
    assert session.get.call_count == 2


def test_get_with_retries_rejects_oversized_content_length_before_streaming() -> None:
    closed = False
    streamed = False

    class _HeaderTooLargeResponse:
        status_code = 200
        headers = {"Content-Length": "2048"}

        def iter_content(self, chunk_size: int = 65536):
            _ = chunk_size
            nonlocal streamed
            streamed = True
            return iter([b"payload"])

        def close(self) -> None:
            nonlocal closed
            closed = True

    session = MagicMock()
    session.get.return_value = _HeaderTooLargeResponse()

    with pytest.raises(DownloadError, match="exceeds maximum allowed size of 512 bytes"):
        get_with_retries("https://example.com/huge", session=session, max_bytes=512)
    assert closed is True
    assert streamed is False


def test_get_with_retries_closes_owned_session(monkeypatch: pytest.MonkeyPatch) -> None:
    created_sessions: list[MagicMock] = []

    def _fake_create_session() -> MagicMock:
        sess = MagicMock()
        sess.get.return_value = MagicMock(status_code=200, content=b"ok")
        created_sessions.append(sess)
        return sess

    monkeypatch.setattr("famex.io.http.create_session", _fake_create_session)
    resp = get_with_retries("https://example.com/ok", session=None)
    assert resp.status_code == 200
    assert len(created_sessions) == 1
    created_sessions[0].close.assert_called_once()
