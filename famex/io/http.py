"""Shared HTTP download helpers for FAMEX."""

from __future__ import annotations

import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import requests

from famex.core.exceptions import DownloadError

USER_AGENT = "famex (https://github.com/rlaplaza-lab/famex)"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_BYTES = 512 * 1024 * 1024
_STREAM_CHUNK_SIZE = 65536
RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0)
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def _validate_http_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"Unsupported URL {url!r}; only http and https URLs with a host are allowed"
        )


def _close_response(response: requests.Response) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def _enforce_max_bytes(response: Any, url: str, max_bytes: int) -> None:
    headers = getattr(response, "headers", None)
    if isinstance(headers, Mapping):
        raw_length = headers.get("Content-Length")
        if isinstance(raw_length, (int, str)):
            try:
                content_length = int(raw_length)
            except ValueError:
                content_length = None
            if content_length is not None and content_length > max_bytes:
                _close_response(response)
                raise DownloadError(
                    f"Response from {url} exceeds maximum allowed size of {max_bytes} bytes"
                )

    iter_content = getattr(response, "iter_content", None)
    is_real_response = isinstance(response, requests.Response)
    use_stream = is_real_response or (
        callable(iter_content) and not hasattr(iter_content, "assert_called")
    )
    if use_stream and callable(iter_content):
        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in iter_content(chunk_size=_STREAM_CHUNK_SIZE):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    _close_response(response)
                    raise DownloadError(
                        f"Response from {url} exceeds maximum allowed size of {max_bytes} bytes"
                    )
                chunks.append(chunk)
        finally:
            if is_real_response:
                _close_response(response)
        body = b"".join(chunks)
        if is_real_response:
            response._content = body
            response._content_consumed = True
        else:
            try:
                response._content = body
            except AttributeError:
                pass
        return

    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)):
        if len(content) > max_bytes:
            _close_response(response)
            raise DownloadError(
                f"Response from {url} exceeds maximum allowed size of {max_bytes} bytes"
            )
        return

    text = getattr(response, "text", None)
    if isinstance(text, str) and len(text.encode("utf-8")) > max_bytes:
        _close_response(response)
        raise DownloadError(
            f"Response from {url} exceeds maximum allowed size of {max_bytes} bytes"
        )


def create_session(*, user_agent: str = USER_AGENT) -> requests.Session:
    """Return a ``requests.Session`` with the FAMEX User-Agent."""
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    return session


def get_with_retries(
    url: str,
    *,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    retry_status_codes: Collection[int] = TRANSIENT_STATUS_CODES,
    retry_delays: Sequence[float] = RETRY_DELAYS_S,
    allow_redirects: bool = False,
    max_bytes: int | None = DEFAULT_MAX_BYTES,
) -> requests.Response:
    """GET ``url`` with retries on transient status codes and transport errors."""
    _validate_http_url(url)
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    owns_session = session is None
    active = session if session is not None else create_session()
    retry_codes = frozenset(retry_status_codes)
    delays: tuple[float | None, ...] = (*retry_delays, None)
    last_error: requests.RequestException | None = None

    try:
        for delay in delays:
            try:
                response = active.get(
                    url,
                    timeout=timeout,
                    allow_redirects=allow_redirects,
                    stream=max_bytes is not None,
                )
            except requests.RequestException as exc:
                last_error = exc
                if delay is None:
                    break
                time.sleep(delay)
                continue
            if response.status_code not in retry_codes or delay is None:
                if max_bytes is not None:
                    _enforce_max_bytes(response, url, max_bytes)
                return response
            _close_response(response)
            time.sleep(delay)
    finally:
        if owns_session:
            active.close()

    detail = f": {last_error}" if last_error is not None else ""
    raise DownloadError(f"Failed to GET {url}{detail}") from last_error
