"""Tests for shared HTTPS helpers."""

from __future__ import annotations

import datetime
import email.utils
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
import requests
from requests.structures import CaseInsensitiveDict

from famex.core.exceptions import DownloadError
from famex.io.http import (
    PUBCHEM_ALLOWED_HOSTS,
    USER_AGENT,
    _parse_retry_after_seconds,
    create_session,
    get_with_retries,
    redact_url_for_display,
    validate_https_url,
)

_ALLOWED = frozenset({"example.com", ".example.org"})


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


def test_create_session_sets_user_agent() -> None:
    session = create_session()
    try:
        assert session.headers["User-Agent"] == USER_AGENT
    finally:
        session.close()


def test_get_with_retries_transient_status_and_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("famex.io.http.time.sleep", sleeps.append)

    r1 = _StubResponse(status_code=503, headers={"RETRY-AFTER": "120"})
    r2 = _StubResponse(status_code=200, chunks=(b"ok",))
    session = MagicMock()
    session.get.side_effect = [r1, r2]

    result = get_with_retries(
        "https://example.com/x",
        session=session,
        allowed_hosts=_ALLOWED,
        retry_delays=(1.0,),
    )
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
        get_with_retries(
            "https://example.com/x",
            session=session2,
            allowed_hosts=_ALLOWED,
            retry_delays=(0.0,),
        )
    assert r503.closed is True

    # Exhausted transport error raises DownloadError.
    session3 = MagicMock()
    session3.get.side_effect = requests.ConnectionError("down")
    with pytest.raises(DownloadError, match="Failed to GET"):
        get_with_retries(
            "https://example.com/x",
            session=session3,
            allowed_hosts=_ALLOWED,
            retry_delays=(0.0,),
        )


def test_get_with_retries_enforces_max_bytes_and_mid_stream_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("famex.io.http.time.sleep", lambda _delay: None)
    session = MagicMock()

    # Chunk-by-chunk cap stops early and closes response.
    oversized = _StubResponse(chunks=(b"a" * 64,) * 10)
    session.get.return_value = oversized
    with pytest.raises(DownloadError, match="exceeds maximum allowed size"):
        get_with_retries(
            "https://example.com/big", session=session, allowed_hosts=_ALLOWED, max_bytes=100
        )
    assert oversized.closed is True
    assert oversized.consumed == 2

    # UTF-8 multi-byte string chunks count encoded byte length.
    utf8_resp = _StubResponse(chunks=("é" * 4,))
    session.get.return_value = utf8_resp
    with pytest.raises(DownloadError, match="exceeds maximum allowed size"):
        get_with_retries(
            "https://example.com/utf8", session=session, allowed_hosts=_ALLOWED, max_bytes=6
        )
    assert utf8_resp.closed is True

    # Oversized Content-Length rejected before iterating chunks.
    header_big = _StubResponse(headers={"content-Length": "2048"}, chunks=(b"payload",))
    session.get.return_value = header_big
    with pytest.raises(DownloadError, match="exceeds maximum allowed size of 512 bytes"):
        get_with_retries(
            "https://example.com/huge", session=session, allowed_hosts=_ALLOWED, max_bytes=512
        )
    assert header_big.closed is True
    assert header_big.consumed == 0

    with pytest.raises(ValueError, match="max_bytes must be positive"):
        get_with_retries(
            "https://example.com/x", session=session, allowed_hosts=_ALLOWED, max_bytes=0
        )

    # Mid-stream RequestException closes first response and retries cleanly.
    first = _StubResponse(
        chunks=(b"partial",),
        error=requests.exceptions.ChunkedEncodingError("reset"),
    )
    second = _StubResponse(chunks=(b"complete",))
    session.get.side_effect = [first, second]
    result = get_with_retries(
        "https://example.com/stream",
        session=session,
        allowed_hosts=_ALLOWED,
        retry_delays=(0.0,),
        max_bytes=1024,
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
    resp = get_with_retries(
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/962/JSON", session=None
    )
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
        "http://pubchem.ncbi.nlm.nih.gov/plain",
        "file:///etc/passwd",
        "ftp://pubchem.ncbi.nlm.nih.gov/file",
        "https://",
        "not-a-url",
        "https://127.0.0.1/secret",
        "https://localhost/secret",
        "https://169.254.169.254/latest/meta-data/",
        "https://evil.example.com/secret",
        "https://pubchem.ncbi.nlm.nih.gov.evil.com/secret",
        "https://user:supersecret@pubchem.ncbi.nlm.nih.gov/secret",
        "https://pubchem.ncbi.nlm.nih.gov:99999/secret",
        "https://pubchem.ncbi.nlm.nih.gov/bad\nline",
    ],
)
def test_validate_https_url_enforces_scheme_host_allowlist_and_redacts_secrets(
    bad_url: str,
) -> None:
    with pytest.raises(DownloadError, match="Refusing|Malformed") as exc_info:
        validate_https_url(bad_url, allowed_hosts=PUBCHEM_ALLOWED_HOSTS, context_label="PubChem")
    assert "supersecret" not in str(exc_info.value)


def test_validate_https_url_accepts_exact_and_suffix_hosts() -> None:
    validate_https_url(
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/962/JSON",
        allowed_hosts=PUBCHEM_ALLOWED_HOSTS,
    )
    validate_https_url("https://sub.example.org/x", allowed_hosts=_ALLOWED)
    # Suffix rule ".example.org" does not match bare "example.org" or "evil-example.org".
    for rejected in ("https://example.org/x", "https://evil-example.org/x"):
        with pytest.raises(DownloadError, match="disallowed host"):
            validate_https_url(rejected, allowed_hosts=_ALLOWED)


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


def test_https_redirects_enforce_allowlist_deadline_and_block_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # HTTP downgrade blocked
    session = MagicMock()
    session.get.return_value = _StubResponse(
        status_code=302, headers={"Location": "http://example.com/a"}
    )
    with pytest.raises(DownloadError, match="non-HTTPS redirect"):
        get_with_retries(
            "https://example.com/start",
            allowed_hosts=_ALLOWED,
            allow_redirects=True,
            max_bytes=1024,
            context_label="PubChem",
            session=session,
        )

    # Disallowed redirect host blocked
    session_evil = MagicMock()
    session_evil.get.return_value = _StubResponse(
        status_code=302, headers={"Location": "https://evil.invalid/steal"}
    )
    with pytest.raises(DownloadError, match="disallowed host"):
        get_with_retries(
            "https://example.com/start",
            allowed_hosts=_ALLOWED,
            allow_redirects=True,
            session=session_evil,
        )

    # Missing Location header raises
    session_noloc = MagicMock()
    session_noloc.get.return_value = _StubResponse(status_code=302, headers={})
    with pytest.raises(DownloadError, match="without Location"):
        get_with_retries(
            "https://example.com/start",
            allowed_hosts=_ALLOWED,
            allow_redirects=True,
            session=session_noloc,
        )

    # Valid redirect to allowed host succeeds
    r_hop = _StubResponse(status_code=302, headers={"location": "https://cdn.example.org/final"})
    r_ok = _StubResponse(status_code=200, chunks=(b"done",))
    session_redir = MagicMock()
    session_redir.get.side_effect = [r_hop, r_ok]
    resp = get_with_retries(
        "https://example.com/start",
        allowed_hosts=_ALLOWED,
        allow_redirects=True,
        max_bytes=1024,
        session=session_redir,
    )
    assert resp._content == b"done"
    assert r_hop.closed is True

    # Shared deadline aborts redirect loop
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
            allowed_hosts=_ALLOWED,
            allow_redirects=True,
            max_bytes=1024,
            context_label="PubChem",
            session=session2,
            max_total_seconds=10.0,
        )

    for bad_kw in ({"timeout": float("nan")}, {"max_total_seconds": float("nan")}):
        with pytest.raises(ValueError, match="finite"):
            get_with_retries(
                "https://example.com/ok",
                allowed_hosts=_ALLOWED,
                session=session2,
                **bad_kw,
            )
