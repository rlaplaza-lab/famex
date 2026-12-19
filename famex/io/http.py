"""Shared HTTP download helpers for FAMEX."""

from __future__ import annotations

import contextlib
import ipaddress
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse

import requests

from famex.core.exceptions import DownloadError
from famex.utils.device import BYTES_PER_MB

USER_AGENT = "famex (https://github.com/rlaplaza-lab/famex)"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_BYTES = 512 * BYTES_PER_MB
DEFAULT_MAX_TOTAL_SECONDS = 1800.0
_STREAM_CHUNK_SIZE = 65536
_MAX_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0)
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def redact_url_for_display(url: str) -> str:
    """Strip credentials, query parameters, and fragments before logging/storing."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return "<invalid-url>"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None and _is_non_public_ip(mapped):
        return True
    return bool(
        not ip_obj.is_global
        or ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _decode_numeric_ipv4(hostname: str) -> tuple[ipaddress.IPv4Address | None, bool]:
    """Detect shorthand, octal, hex, or integer IPv4 literals accepted by OS resolvers."""
    parts = hostname.split(".")
    if not (1 <= len(parts) <= 4):
        return None, False
    for part in parts:
        if not part:
            return None, False
        if part.startswith(("0x", "0X")):
            if len(part) < 3 or not all(ch in "0123456789abcdefABCDEF" for ch in part[2:]):
                return None, False
        elif not part.isdigit():
            return None, False

    vals: list[int] = []
    for part in parts:
        try:
            if part.startswith(("0x", "0X")):
                vals.append(int(part, 16))
            elif len(part) > 1 and part.startswith("0"):
                vals.append(int(part, 8))
            else:
                vals.append(int(part, 10))
        except ValueError:
            return None, True

    addr: int | None = None
    if len(vals) == 1 and 0 <= vals[0] <= 0xFFFFFFFF:
        addr = vals[0]
    elif len(vals) == 2 and 0 <= vals[0] <= 0xFF and 0 <= vals[1] <= 0xFFFFFF:
        addr = (vals[0] << 24) | vals[1]
    elif (
        len(vals) == 3 and 0 <= vals[0] <= 0xFF and 0 <= vals[1] <= 0xFF and 0 <= vals[2] <= 0xFFFF
    ):
        addr = (vals[0] << 24) | (vals[1] << 16) | vals[2]
    elif len(vals) == 4 and all(0 <= v <= 0xFF for v in vals):
        addr = (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]

    if addr is None:
        return None, True
    return ipaddress.IPv4Address(addr), True


def _classify_non_public_host(raw_hostname: str) -> tuple[str, str | None]:
    """Return ``(normalized_host, issue_label)`` where ``issue_label`` is ``None`` if public."""
    hostname = raw_hostname.lower().rstrip(".")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".localhost"):
        return hostname, "loopback host"
    ip_candidate = hostname.split("%", 1)[0] if ":" in hostname else hostname
    try:
        ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(
            ip_candidate
        )
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if _is_non_public_ip(ip_obj):
            return hostname, "non-public IP"
        return hostname, None
    if ":" not in hostname:
        decoded_v4, is_numeric_v4 = _decode_numeric_ipv4(hostname)
        if is_numeric_v4:
            if decoded_v4 is None:
                return hostname, "invalid IP literal"
            if _is_non_public_ip(decoded_v4):
                return hostname, "non-public IP"
            return hostname, "non-canonical IP literal"
    return hostname, None


def _validate_http_url(
    url: str,
    *,
    forbid_private_redirect: bool = False,
    forbid_private_host: bool = False,
) -> None:
    if not isinstance(url, str) or not url or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise ValueError(
            f"Unsupported URL {url!r}; only http and https URLs with a host are allowed"
        )
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.hostname:
        raise ValueError(
            f"Unsupported URL {url!r}; only http and https URLs with a host are allowed"
        )
    if forbid_private_redirect or forbid_private_host:
        hostname, issue = _classify_non_public_host(parsed.hostname)
        if issue is not None:
            action = "redirect to" if forbid_private_redirect else "request to"
            raise DownloadError(f"Refusing {action} {issue} {hostname!r}")


def validate_https_public_url(
    url: str,
    *,
    context_label: str,
    is_redirect: bool = False,
) -> None:
    """Validate that ``url`` is an HTTPS URL without credentials or private/loopback hosts."""
    kind = "redirect" if is_redirect else "URL"
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise DownloadError(f"Malformed {kind} while downloading {context_label}") from exc

    if parsed.scheme.lower() != "https" or not parsed.hostname:
        if is_redirect:
            raise DownloadError(
                f"Refusing non-HTTPS redirect while downloading {context_label}: "
                f"{redact_url_for_display(url)}"
            )
        raise DownloadError(
            f"Refusing to download {context_label} from non-HTTPS URL: "
            f"{redact_url_for_display(url)}"
        )

    if parsed.username is not None or parsed.password is not None:
        raise DownloadError(f"Refusing {kind} with embedded credentials for {context_label}")

    hostname, issue = _classify_non_public_host(parsed.hostname)
    if issue is not None:
        raise DownloadError(
            f"Refusing {kind} to {issue} '{hostname}' while downloading {context_label}"
        )


def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        close()


def _check_content_length(response: Any, display_url: str, max_bytes: int) -> None:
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
                    f"Response from {display_url} exceeds maximum allowed size of {max_bytes} bytes"
                )


def _wrap_streaming_max_bytes(
    response: Any,
    url: str,
    max_bytes: int,
    *,
    deadline: float | None = None,
) -> Callable[..., Iterator[Any]] | None:
    """Enforce ``max_bytes`` and ``deadline`` chunk-by-chunk without buffering in RAM."""
    display_url = redact_url_for_display(url)
    _check_content_length(response, display_url, max_bytes)

    raw_iter_content = getattr(response, "iter_content", None)
    if not callable(raw_iter_content):
        content = getattr(response, "content", None)
        if isinstance(content, (bytes, bytearray)):
            if len(content) > max_bytes:
                _close_response(response)
                raise DownloadError(
                    f"Response from {display_url} exceeds maximum allowed size of {max_bytes} bytes"
                )
            return None
        text = getattr(response, "text", None)
        if isinstance(text, str) and len(text.encode("utf-8")) > max_bytes:
            _close_response(response)
            raise DownloadError(
                f"Response from {display_url} exceeds maximum allowed size of {max_bytes} bytes"
            )
        return None

    def _guarded_iter_content(chunk_size: int = _STREAM_CHUNK_SIZE, **kwargs: Any) -> Iterator[Any]:
        total = 0
        try:
            for chunk in raw_iter_content(chunk_size=chunk_size, **kwargs):
                if deadline is not None and time.monotonic() > deadline:
                    raise DownloadError(f"Timed out while streaming response from {display_url}")
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise DownloadError(
                        f"Response from {display_url} exceeds maximum allowed size of "
                        f"{max_bytes} bytes"
                    )
                yield chunk
        except Exception:
            _close_response(response)
            raise

    with contextlib.suppress(AttributeError):
        response.iter_content = _guarded_iter_content
    return _guarded_iter_content


def _enforce_max_bytes(
    response: Any,
    url: str,
    max_bytes: int,
    *,
    deadline: float | None = None,
) -> None:
    guarded = _wrap_streaming_max_bytes(response, url, max_bytes, deadline=deadline)
    if guarded is None:
        return
    body = b"".join(guarded(chunk_size=_STREAM_CHUNK_SIZE))
    is_real_response = isinstance(response, requests.Response)
    if is_real_response:
        _close_response(response)
        response._content = body
        response._content_consumed = True
    else:
        with contextlib.suppress(AttributeError):
            response._content = body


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
    stream: bool = False,
) -> requests.Response:
    """GET ``url`` with retries on transient status codes and transport errors."""
    _validate_http_url(url, forbid_private_host=True)
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    owns_session = session is None
    keep_session_open = False
    active = session if session is not None else create_session()
    retry_codes = frozenset(retry_status_codes)
    delays: tuple[float | None, ...] = (*retry_delays, None)
    last_error: requests.RequestException | None = None
    initial_scheme = urlparse(url).scheme.lower()
    display_initial_url = redact_url_for_display(url)
    deadline = time.monotonic() + max(timeout, max_total_seconds) if max_total_seconds > 0 else None

    try:
        for delay in delays:
            if deadline is not None and time.monotonic() > deadline:
                raise DownloadError(f"Timed out while fetching {display_initial_url}")
            try:
                current_url = url
                for _hop in range((_MAX_REDIRECTS if allow_redirects else 0) + 1):
                    if deadline is not None and time.monotonic() > deadline:
                        raise DownloadError(f"Timed out while fetching {display_initial_url}")
                    req_timeout = (
                        min(timeout, max(0.001, deadline - time.monotonic()))
                        if deadline is not None
                        else timeout
                    )
                    response = active.get(
                        current_url,
                        timeout=req_timeout,
                        allow_redirects=False,
                        stream=bool(stream or max_bytes is not None),
                    )
                    if allow_redirects and response.status_code in _REDIRECT_STATUS_CODES:
                        location = response.headers.get("Location") or response.headers.get(
                            "location"
                        )
                        _close_response(response)
                        if not isinstance(location, str) or not location:
                            raise DownloadError(
                                "Redirect without Location header from "
                                f"{redact_url_for_display(current_url)}"
                            )
                        next_url = urljoin(current_url, location)
                        try:
                            _validate_http_url(next_url, forbid_private_redirect=True)
                        except ValueError as exc:
                            raise DownloadError(
                                f"Invalid redirect target {redact_url_for_display(next_url)!r}"
                            ) from exc
                        if (
                            initial_scheme == "https"
                            and urlparse(next_url).scheme.lower() != "https"
                        ):
                            raise DownloadError(
                                "Refusing HTTPS-to-HTTP redirect to "
                                f"{redact_url_for_display(next_url)!r}"
                            )
                        current_url = next_url
                        continue
                    break
                else:
                    raise DownloadError(f"Too many redirects while fetching {display_initial_url}")

                if response.status_code not in retry_codes or delay is None:
                    if stream:
                        if max_bytes is not None:
                            _wrap_streaming_max_bytes(
                                response, current_url, max_bytes, deadline=deadline
                            )
                        if owns_session:
                            orig_close = getattr(response, "close", None)

                            def _close_stream_and_session(
                                _orig_close: Any = orig_close,
                            ) -> None:
                                if callable(_orig_close):
                                    _orig_close()
                                active.close()

                            with contextlib.suppress(AttributeError):
                                response.close = _close_stream_and_session  # type: ignore[method-assign]
                                keep_session_open = True
                    elif max_bytes is not None:
                        _enforce_max_bytes(response, current_url, max_bytes, deadline=deadline)
                    return response
                _close_response(response)
            except requests.RequestException as exc:
                last_error = exc
                if delay is None:
                    break
            if delay is not None:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise DownloadError(
                            f"Timed out while fetching {display_initial_url}"
                        ) from last_error
                    time.sleep(min(delay, remaining))
                else:
                    time.sleep(delay)
    finally:
        if owns_session and not keep_session_open:
            active.close()

    detail = f": {last_error}" if last_error is not None else ""
    raise DownloadError(f"Failed to GET {display_initial_url}{detail}") from last_error


def get_https_with_redirects(
    url: str,
    *,
    max_bytes: int,
    context_label: str,
    session: requests.Session | None = None,
    stream: bool = False,
) -> requests.Response:
    """GET an HTTPS URL following up to ``_MAX_REDIRECTS`` validated HTTPS-only hops."""
    validate_https_public_url(url, context_label=context_label, is_redirect=False)
    current_url = url
    for _hop in range(_MAX_REDIRECTS + 1):
        response = get_with_retries(
            current_url,
            session=session,
            max_bytes=max_bytes,
            stream=stream,
        )
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int) and status_code in _REDIRECT_STATUS_CODES:
            headers = getattr(response, "headers", None)
            location = None
            if headers is not None and hasattr(headers, "get"):
                location = headers.get("Location") or headers.get("location")
            _close_response(response)
            if not isinstance(location, str) or not location:
                raise DownloadError(
                    f"Redirect without Location header while downloading {context_label}"
                )
            next_url = urljoin(current_url, location)
            validate_https_public_url(next_url, context_label=context_label, is_redirect=True)
            current_url = next_url
            continue
        return response
    raise DownloadError(f"Too many redirects while downloading {context_label}")
