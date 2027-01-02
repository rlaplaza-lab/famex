"""Lightweight HTTPS fetch helpers with host allowlisting, size caps, and retries."""

from __future__ import annotations

import contextlib
import datetime
import email.utils
import time
from collections.abc import Collection, Sequence
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse

import requests

from famex.core.exceptions import DownloadError
from famex.utils.device import BYTES_PER_MB
from famex.utils.validation import require_non_negative_float, require_positive_float

USER_AGENT = "famex (https://github.com/rlaplaza-lab/famex)"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_BYTES = 16 * BYTES_PER_MB
DEFAULT_MAX_TOTAL_SECONDS = 120.0
RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0)
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
PUBCHEM_ALLOWED_HOSTS: frozenset[str] = frozenset({"pubchem.ncbi.nlm.nih.gov"})

_STREAM_CHUNK_SIZE = 65536
_MAX_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_MIN_REQUEST_TIMEOUT_S = 0.001
_RETRY_AFTER_CAP_S = 60.0


def redact_url_for_display(url: object) -> str:
    """Strip credentials, query parameters, and fragments before logging/display."""
    if not isinstance(url, str):
        return "<invalid-url>"
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return "<invalid-url>"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host
    return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))


def _host_allowed(hostname: str, allowed_hosts: Collection[str]) -> bool:
    norm = hostname.lower().rstrip(".")
    for pattern in allowed_hosts:
        pat = pattern.lower().rstrip(".")
        if pat.startswith("."):
            if norm.endswith(pat) and len(norm) > len(pat):
                return True
        elif norm == pat:
            return True
    return False


def validate_https_url(
    url: str,
    *,
    allowed_hosts: Collection[str] = PUBCHEM_ALLOWED_HOSTS,
    context_label: str = "resource",
    is_redirect: bool = False,
) -> None:
    """Validate that ``url`` is an HTTPS URL without credentials on an allowed host."""
    kind = "redirect" if is_redirect else "URL"
    if not isinstance(url, str) or not url or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise DownloadError(f"Malformed {kind} while downloading {context_label}")
    try:
        parsed = urlparse(url)
        _ = parsed.port
    except ValueError as exc:
        raise DownloadError(f"Malformed {kind} while downloading {context_label}") from exc

    display = redact_url_for_display(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        action = (
            f"non-HTTPS redirect while downloading {context_label}"
            if is_redirect
            else f"to download {context_label} from non-HTTPS URL"
        )
        raise DownloadError(f"Refusing {action}: {display}")
    if parsed.username is not None or parsed.password is not None:
        raise DownloadError(f"Refusing {kind} with embedded credentials for {context_label}")
    if not _host_allowed(parsed.hostname, allowed_hosts):
        raise DownloadError(
            f"Refusing {kind} to disallowed host {parsed.hostname!r} while downloading {context_label}"
        )


def _parse_retry_after_seconds(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    stripped = raw.strip()
    try:
        delay = float(stripped)
        return delay if delay > 0.0 else None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    delta = (dt - datetime.datetime.now(datetime.UTC)).total_seconds()
    return delta if delta > 0.0 else None


def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def _enforce_max_bytes(
    response: Any,
    url: str,
    max_bytes: int | None,
    *,
    deadline: float | None = None,
) -> None:
    """Read ``response`` incrementally, enforcing optional ``max_bytes`` and ``deadline``."""
    display_url = redact_url_for_display(url)
    too_large_msg = (
        f"Response from {display_url} exceeds maximum allowed size of {max_bytes} bytes"
        if max_bytes is not None
        else ""
    )
    if max_bytes is not None:
        headers = getattr(response, "headers", None)
        raw_length = headers.get("Content-Length") if headers is not None else None
        if isinstance(raw_length, (int, str)):
            with contextlib.suppress(ValueError):
                if int(raw_length) > max_bytes:
                    _close_response(response)
                    raise DownloadError(too_large_msg)

    parts: list[bytes] = []
    total = 0
    try:
        for chunk in response.iter_content(chunk_size=_STREAM_CHUNK_SIZE):
            if deadline is not None and time.monotonic() > deadline:
                raise DownloadError(f"Timed out while streaming response from {display_url}")
            if not chunk:
                continue
            chunk_bytes = chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
            total += len(chunk_bytes)
            if max_bytes is not None and total > max_bytes:
                raise DownloadError(too_large_msg)
            parts.append(chunk_bytes)
    finally:
        _close_response(response)

    body = b"".join(parts)
    if isinstance(response, requests.Response):
        resp_any: Any = response
        resp_any._content = body
        resp_any._content_consumed = True
    else:
        with contextlib.suppress(AttributeError):
            response._content = body


def create_session(*, user_agent: str = USER_AGENT) -> requests.Session:
    """Return a ``requests.Session`` configured with the FAMEX User-Agent."""
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    return session


def _remaining_or_timeout(deadline: float | None, timeout_msg: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DownloadError(timeout_msg)
    return remaining


def _fetch_following_redirects(
    session: requests.Session,
    url: str,
    *,
    allowed_hosts: Collection[str],
    timeout: float,
    deadline: float | None,
    timeout_msg: str,
    allow_redirects: bool,
    stream: bool,
    label: str,
) -> tuple[requests.Response, str]:
    current_url = url
    for _hop in range((_MAX_REDIRECTS if allow_redirects else 0) + 1):
        rem = _remaining_or_timeout(deadline, timeout_msg)
        req_timeout = min(timeout, max(_MIN_REQUEST_TIMEOUT_S, rem)) if rem is not None else timeout
        response = session.get(
            current_url,
            timeout=req_timeout,
            allow_redirects=False,
            stream=stream,
        )
        if not (allow_redirects and response.status_code in _REDIRECT_STATUS_CODES):
            return response, current_url
        headers = getattr(response, "headers", None)
        location = headers.get("Location") if headers is not None else None
        _close_response(response)
        if not isinstance(location, str) or not location:
            raise DownloadError(f"Redirect without Location header while downloading {label}")
        current_url = urljoin(current_url, location)
        validate_https_url(
            current_url, allowed_hosts=allowed_hosts, context_label=label, is_redirect=True
        )
    raise DownloadError(f"Too many redirects while downloading {label}")


def get_with_retries(
    url: str,
    *,
    session: requests.Session | None = None,
    allowed_hosts: Collection[str] = PUBCHEM_ALLOWED_HOSTS,
    timeout: float = DEFAULT_TIMEOUT_S,
    max_total_seconds: float = DEFAULT_MAX_TOTAL_SECONDS,
    retry_status_codes: Collection[int] = TRANSIENT_STATUS_CODES,
    retry_delays: Sequence[float] = RETRY_DELAYS_S,
    allow_redirects: bool = False,
    max_bytes: int | None = DEFAULT_MAX_BYTES,
    context_label: str | None = None,
) -> requests.Response:
    """HTTPS GET ``url`` with host allowlisting, redirect checks, size cap, and retries."""
    label = context_label or "resource"
    validate_https_url(url, allowed_hosts=allowed_hosts, context_label=label, is_redirect=False)
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    timeout = require_positive_float("timeout", timeout)
    max_total_seconds = require_non_negative_float("max_total_seconds", max_total_seconds)

    owns_session = session is None
    active = session if session is not None else create_session()
    retry_codes = frozenset(retry_status_codes)
    delays: tuple[float | None, ...] = (*retry_delays, None)
    last_error: requests.RequestException | None = None
    display_initial_url = redact_url_for_display(url)
    timeout_msg = (
        f"Timed out while downloading {context_label}"
        if context_label is not None
        else f"Timed out while fetching {display_initial_url}"
    )
    deadline = time.monotonic() + max_total_seconds if max_total_seconds > 0 else None
    stream = bool(allow_redirects or max_bytes is not None or deadline is not None)

    try:
        for delay in delays:
            _remaining_or_timeout(deadline, timeout_msg)
            effective_delay = delay
            try:
                response, current_url = _fetch_following_redirects(
                    active,
                    url,
                    allowed_hosts=allowed_hosts,
                    timeout=timeout,
                    deadline=deadline,
                    timeout_msg=timeout_msg,
                    allow_redirects=allow_redirects,
                    stream=stream,
                    label=label,
                )
                last_error = None
                if response.status_code not in retry_codes:
                    if max_bytes is not None or (
                        stream and isinstance(response, requests.Response)
                    ):
                        _enforce_max_bytes(response, current_url, max_bytes, deadline=deadline)
                    return response

                last_status = int(response.status_code)
                headers = getattr(response, "headers", None)
                retry_after = _parse_retry_after_seconds(
                    headers.get("Retry-After") if headers is not None else None
                )
                _close_response(response)
                if delay is None:
                    raise DownloadError(
                        f"Failed to GET {display_initial_url}: HTTP {last_status} after retries"
                    )
                if retry_after is not None:
                    effective_delay = max(delay, min(retry_after, _RETRY_AFTER_CAP_S))
            except requests.RequestException as exc:
                last_error = exc
                if delay is None:
                    break
            if effective_delay is not None:
                rem = _remaining_or_timeout(deadline, timeout_msg)
                if rem is not None and rem <= effective_delay:
                    raise DownloadError(timeout_msg) from last_error
                time.sleep(effective_delay)
    finally:
        if owns_session:
            active.close()

    raise DownloadError(f"Failed to GET {display_initial_url}: {last_error}") from last_error


__all__ = [
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_TOTAL_SECONDS",
    "DEFAULT_TIMEOUT_S",
    "PUBCHEM_ALLOWED_HOSTS",
    "RETRY_DELAYS_S",
    "TRANSIENT_STATUS_CODES",
    "USER_AGENT",
    "create_session",
    "get_with_retries",
    "redact_url_for_display",
    "validate_https_url",
]
