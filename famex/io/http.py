"""Shared HTTP download helpers for FAMEX."""

from __future__ import annotations

import ipaddress
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from famex.core.exceptions import DownloadError

USER_AGENT = "famex (https://github.com/rlaplaza-lab/famex)"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL_SECONDS = 1800.0
_STREAM_CHUNK_SIZE = 65536
_MAX_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0)
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def _validate_http_url(url: str, *, forbid_private_redirect: bool = False) -> None:
    if not isinstance(url, str) or not url or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise ValueError(
            f"Unsupported URL {url!r}; only http and https URLs with a host are allowed"
        )
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.hostname:
        raise ValueError(
            f"Unsupported URL {url!r}; only http and https URLs with a host are allowed"
        )
    if forbid_private_redirect:
        hostname = parsed.hostname.lower().rstrip(".")
        if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".localhost"):
            raise DownloadError(f"Refusing redirect to loopback host {hostname!r}")
        try:
            ip_obj = ipaddress.ip_address(hostname)
        except ValueError:
            ip_obj = None
        if ip_obj is not None and (
            ip_obj.is_loopback
            or ip_obj.is_private
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise DownloadError(f"Refusing redirect to non-public IP {hostname!r}")


def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def _enforce_max_bytes(
    response: Any,
    url: str,
    max_bytes: int,
    *,
    deadline: float | None = None,
) -> None:
    headers = getattr(response, "headers", None)
    if isinstance(headers, Mapping):
        raw_length = headers.get("Content-Length") or headers.get("content-length")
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
    if callable(iter_content):
        buffer = bytearray()
        try:
            for chunk in iter_content(chunk_size=_STREAM_CHUNK_SIZE):
                if deadline is not None and time.monotonic() > deadline:
                    raise DownloadError(f"Timed out while streaming response from {url}")
                if not chunk:
                    continue
                if len(buffer) + len(chunk) > max_bytes:
                    raise DownloadError(
                        f"Response from {url} exceeds maximum allowed size of {max_bytes} bytes"
                    )
                buffer.extend(chunk)
        except Exception:
            _close_response(response)
            raise
        if is_real_response:
            _close_response(response)
        body = bytes(buffer)
        buffer.clear()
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
    max_total_seconds: float = DEFAULT_MAX_TOTAL_SECONDS,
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
    initial_scheme = urlparse(url).scheme.lower()

    try:
        for delay in delays:
            try:
                current_url = url
                for _hop in range((_MAX_REDIRECTS if allow_redirects else 0) + 1):
                    deadline = (
                        time.monotonic() + max(timeout, max_total_seconds)
                        if max_total_seconds > 0
                        else None
                    )
                    response = active.get(
                        current_url,
                        timeout=timeout,
                        allow_redirects=False,
                        stream=max_bytes is not None,
                    )
                    if allow_redirects and response.status_code in _REDIRECT_STATUS_CODES:
                        location = response.headers.get("Location") or response.headers.get(
                            "location"
                        )
                        _close_response(response)
                        if not isinstance(location, str) or not location:
                            raise DownloadError(
                                f"Redirect without Location header from {current_url}"
                            )
                        next_url = urljoin(current_url, location)
                        try:
                            _validate_http_url(next_url, forbid_private_redirect=True)
                        except ValueError as exc:
                            raise DownloadError(
                                f"Invalid redirect target {next_url!r}: {exc}"
                            ) from exc
                        if (
                            initial_scheme == "https"
                            and urlparse(next_url).scheme.lower() != "https"
                        ):
                            raise DownloadError(f"Refusing HTTPS-to-HTTP redirect to {next_url!r}")
                        current_url = next_url
                        continue
                    break
                else:
                    raise DownloadError(f"Too many redirects while fetching {url}")

                if response.status_code not in retry_codes or delay is None:
                    if max_bytes is not None:
                        _enforce_max_bytes(response, current_url, max_bytes, deadline=deadline)
                    return response
                _close_response(response)
            except requests.RequestException as exc:
                last_error = exc
                if delay is None:
                    break
            if delay is not None:
                time.sleep(delay)
    finally:
        if owns_session:
            active.close()

    detail = f": {last_error}" if last_error is not None else ""
    raise DownloadError(f"Failed to GET {url}{detail}") from last_error
