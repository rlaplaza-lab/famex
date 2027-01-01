"""Shared HTTPS fetch helpers with SSRF protection and DNS public-IP pinning."""

from __future__ import annotations

import contextlib
import datetime
import email.utils
import ipaddress
import socket
import string
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter
from requests.auth import AuthBase
from urllib3.connection import HTTPSConnection
from urllib3.connectionpool import HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NameResolutionError, NewConnectionError
from urllib3.util import connection as urllib3_connection
from urllib3.util.timeout import _DEFAULT_TIMEOUT as _URLLIB3_DEFAULT_TIMEOUT

from famex.core.exceptions import DownloadError
from famex.utils.device import BYTES_PER_MB
from famex.utils.validation import require_non_negative_float, require_positive_float

USER_AGENT = "famex (https://github.com/rlaplaza-lab/famex)"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_BYTES = 16 * BYTES_PER_MB
DEFAULT_MAX_TOTAL_SECONDS = 120.0
RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0)
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

_STREAM_CHUNK_SIZE = 65536
_MAX_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_MIN_REQUEST_TIMEOUT_S = 0.001
_RETRY_AFTER_CAP_S = 60.0
_HEX_DIGITS = frozenset(string.hexdigits)
_REDIRECT_HEADER_ALLOWLIST = frozenset(
    {"user-agent", "accept", "accept-encoding", "accept-language"}
)


class _NoAuth(AuthBase):
    """Auth override suppressing ``session.auth`` on cross-origin redirects."""

    def __call__(self, r: requests.PreparedRequest) -> requests.PreparedRequest:
        return r


_NO_AUTH = _NoAuth()


def redact_url_for_display(url: object) -> str:
    """Strip credentials, query parameters, and fragments before logging/storing."""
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


_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None and _is_non_public_ip(ip_obj.ipv4_mapped):
            return True
        if ip_obj.sixtofour is not None and _is_non_public_ip(ip_obj.sixtofour):
            return True
        if ip_obj.teredo is not None and any(_is_non_public_ip(addr) for addr in ip_obj.teredo):
            return True
        if ip_obj in _NAT64_WELL_KNOWN_PREFIX and _is_non_public_ip(
            ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
        ):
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
    if not (1 <= len(parts) <= 4) or not all(
        part
        and (
            part.isdigit()
            or (part.startswith(("0x", "0X")) and len(part) > 2 and set(part[2:]) <= _HEX_DIGITS)
        )
        for part in parts
    ):
        return None, False
    try:
        return ipaddress.IPv4Address(socket.inet_aton(hostname)), True
    except OSError:
        return None, True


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
        return hostname, ("non-public IP" if _is_non_public_ip(ip_obj) else None)
    if ":" not in hostname:
        decoded_v4, is_numeric_v4 = _decode_numeric_ipv4(hostname)
        if is_numeric_v4:
            if decoded_v4 is None:
                return hostname, "invalid IP literal"
            return hostname, (
                "non-public IP" if _is_non_public_ip(decoded_v4) else "non-canonical IP literal"
            )
    return hostname, None


def _resolve_public_addrinfos(
    hostname: str,
    port: int | None = None,
) -> list[Any]:
    """Resolve ``hostname`` once and verify every returned IP address is public."""
    _, host_issue = _classify_non_public_host(hostname)
    if host_issue is not None:
        raise DownloadError(f"Refusing request to {host_issue} {hostname!r}")

    family = urllib3_connection.allowed_gai_family()
    infos = socket.getaddrinfo(hostname, port, family, socket.SOCK_STREAM)
    validated: list[Any] = []
    for info in infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_non_public_ip(ip_obj):
            raise DownloadError(f"Refusing request to host {hostname!r} resolving to non-public IP")
        validated.append(info)
    return validated


def _connect_pinned_public_socket(conn: Any) -> socket.socket:
    """Open a TCP socket using a single DNS resolution with public-IP pinning (no TOCTOU)."""
    dns_host = getattr(conn, "_dns_host", conn.host)
    try:
        infos = _resolve_public_addrinfos(dns_host, conn.port)
    except DownloadError:
        raise
    except socket.gaierror as exc:
        raise NameResolutionError(conn.host, conn, exc) from exc

    last_err: OSError | None = None
    last_timeout_err: TimeoutError | None = None
    global_default_timeout = socket._GLOBAL_DEFAULT_TIMEOUT  # type: ignore[attr-defined]
    for af, socktype, proto, _canonname, sockaddr in infos:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            urllib3_connection._set_socket_options(sock, conn.socket_options)
            if (
                conn.timeout is not global_default_timeout
                and conn.timeout is not _URLLIB3_DEFAULT_TIMEOUT
            ):
                sock.settimeout(conn.timeout)
            if conn.source_address:
                sock.bind(conn.source_address)
            sock.connect(sockaddr)
            sys.audit("http.client.connect", conn, conn.host, conn.port)
            return sock
        except TimeoutError as exc:
            last_timeout_err = last_err = exc
        except OSError as exc:
            last_err = exc
        if sock is not None:
            sock.close()

    if last_timeout_err is not None and last_err is last_timeout_err:
        raise ConnectTimeoutError(
            conn, f"Connection to {conn.host} timed out. (connect timeout={conn.timeout})"
        ) from last_timeout_err
    if last_err is not None:
        raise NewConnectionError(
            conn, f"Failed to establish a new connection: {last_err}"
        ) from last_err
    raise NewConnectionError(conn, f"No valid public addresses resolved for {conn.host}")


class _PublicIPHTTPSConnection(HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        return _connect_pinned_public_socket(self)


class _PublicIPHTTPSConnectionPool(HTTPSConnectionPool):
    ConnectionCls = _PublicIPHTTPSConnection


class _PinnedPublicHTTPSAdapter(HTTPAdapter):
    """Requests HTTPAdapter enforcing connection-time public-IP DNS pinning for HTTPS."""

    _POOLS = {"https": _PublicIPHTTPSConnectionPool}

    def init_poolmanager(
        self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any
    ) -> None:
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        self.poolmanager.pool_classes_by_scheme = dict(self._POOLS)

    def proxy_manager_for(self, proxy: str, **proxy_kwargs: Any) -> Any:
        manager = super().proxy_manager_for(proxy, **proxy_kwargs)
        manager.pool_classes_by_scheme = {**manager.pool_classes_by_scheme, **self._POOLS}
        return manager


def _parse_retry_after_seconds(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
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


def validate_https_public_url(
    url: str,
    *,
    context_label: str = "resource",
    is_redirect: bool = False,
) -> None:
    """Validate that ``url`` is an HTTPS URL without credentials or non-public hosts."""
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
    hostname, issue = _classify_non_public_host(parsed.hostname)
    if issue is not None:
        raise DownloadError(
            f"Refusing {kind} to {issue} '{hostname}' while downloading {context_label}"
        )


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
    """Return a ``requests.Session`` with the FAMEX User-Agent and HTTPS public-IP pinning."""
    session = requests.Session()
    session.mount("https://", _PinnedPublicHTTPSAdapter())
    session.headers["User-Agent"] = user_agent
    return session


def _remaining_or_timeout(deadline: float | None, timeout_msg: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DownloadError(timeout_msg)
    return remaining


def _canonical_https_origin(url: str) -> tuple[str, int]:
    parsed = urlparse(url)
    return ((parsed.hostname or "").rstrip(".").lower(), parsed.port or 443)


def _fetch_following_redirects(
    session: requests.Session,
    url: str,
    timeout: float,
    deadline: float | None,
    timeout_msg: str,
    allow_redirects: bool,
    stream: bool,
    label: str,
) -> tuple[requests.Response, str]:
    """Perform one GET attempt, validating and following up to ``_MAX_REDIRECTS`` hops."""
    current_url, initial_origin = url, _canonical_https_origin(url)
    for _hop in range((_MAX_REDIRECTS if allow_redirects else 0) + 1):
        rem = _remaining_or_timeout(deadline, timeout_msg)
        req_timeout = min(timeout, max(_MIN_REQUEST_TIMEOUT_S, rem)) if rem is not None else timeout
        get_kwargs: dict[str, Any] = {
            "timeout": req_timeout,
            "allow_redirects": False,
            "stream": stream,
        }
        cross_origin = _canonical_https_origin(current_url) != initial_origin
        if cross_origin:
            s_headers = getattr(session, "headers", None)
            extra = (
                {
                    str(k): None
                    for k in s_headers
                    if str(k).lower() not in _REDIRECT_HEADER_ALLOWLIST
                }
                if isinstance(s_headers, Mapping)
                else {}
            )
            get_kwargs["headers"] = {
                "Authorization": None,
                "Proxy-Authorization": None,
                "Cookie": None,
                **extra,
            }
            get_kwargs["auth"] = _NO_AUTH
        if cross_origin and isinstance(session, requests.Session) and len(session.cookies) > 0:
            saved_cookies = session.cookies
            session.cookies = requests.cookies.RequestsCookieJar()
            try:
                response = session.get(current_url, **get_kwargs)
            finally:
                session.cookies = saved_cookies
        else:
            response = session.get(current_url, **get_kwargs)
        if not (allow_redirects and response.status_code in _REDIRECT_STATUS_CODES):
            return response, current_url
        headers = getattr(response, "headers", None)
        location = headers.get("Location") if headers is not None else None
        _close_response(response)
        if not isinstance(location, str) or not location:
            raise DownloadError(f"Redirect without Location header while downloading {label}")
        current_url = urljoin(current_url, location)
        validate_https_public_url(current_url, context_label=label, is_redirect=True)
    raise DownloadError(f"Too many redirects while downloading {label}")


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
    context_label: str | None = None,
) -> requests.Response:
    """HTTPS GET ``url`` with SSRF checks, redirect validation, and transient retries.

    Non-retryable 3xx/4xx responses are returned to the caller so domain code (e.g.
    PubChem 404 lookup) can inspect ``response.status_code`` directly.
    """
    label = context_label or "resource"
    validate_https_public_url(url, context_label=label, is_redirect=False)
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    timeout = require_positive_float("timeout", timeout)
    max_total_seconds = require_non_negative_float("max_total_seconds", max_total_seconds)

    owns_session = session is None
    active = session if session is not None else create_session()
    if isinstance(active, requests.Session) and not isinstance(
        active.get_adapter("https://"), _PinnedPublicHTTPSAdapter
    ):
        raise DownloadError(
            f"Custom session for {label} must use create_session() for pinned public HTTPS."
        )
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
                    active, url, timeout, deadline, timeout_msg, allow_redirects, stream, label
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
