#!/usr/bin/env python3
"""Push a Kaggle GPU kernel, wait for completion, and report parsed logs."""

from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_REDACT_PATTERNS = (
    re.compile(r"KGAT_[A-Za-z0-9_-]+"),
    re.compile(r"hf_[A-Za-z0-9_-]+"),
    re.compile(r'(?i)"key"\s*:\s*"[^"]+"'),
    re.compile(
        r"(?i)(api[_-]?token|access[_-]?token|kaggle[_-]?key|hf[_-]?token|"
        r"hugging[_-]?face(?:[_-]?hub)?[_-]?token)\s*[:=]\s*\S+"
    ),
)

_ACTIVE_STATUS_MARKERS = ("queued", "running", "pending")
_STATUS_TOKEN_RE = re.compile(
    r"""(?:kernelworkerstatus\.|has\s+status\s*["']?|status\s*[:=]\s*["']?)([a-z0-9_.-]+)""",
    re.IGNORECASE,
)
_STALE_COMPLETE_SECONDS = 300
_MAX_CONSECUTIVE_POLL_FAILURES = 10
_DEFAULT_FETCH_SECONDS = 15
_DEFAULT_WAIT_TIMEOUT_SECONDS = 10800


def redact_text(text: str) -> str:
    redacted = text
    for pattern in _REDACT_PATTERNS:
        redacted = pattern.sub("***", redacted)
    return redacted


def parse_kaggle_log(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    entries: list[dict[str, Any]] = []
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            entries = [item for item in payload if isinstance(item, dict)]
        elif isinstance(payload, dict):
            entries = [payload]
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            while idx < len(text) and text[idx] in "[, \n\r\t]":
                idx += 1
            if idx >= len(text):
                break
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                break
            if isinstance(obj, dict):
                entries.append(obj)
            idx = end

    if not entries:
        return text

    chunks = [data for entry in entries if isinstance(data := entry.get("data"), str)]
    return "".join(chunks) if chunks else text


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run *cmd*, print redacted stdout/stderr, and optionally raise on failure."""
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.stdout:
        print(
            redact_text(completed.stdout),
            end="" if completed.stdout.endswith("\n") else "\n",
            flush=True,
        )
    if completed.stderr:
        print(
            redact_text(completed.stderr),
            end="" if completed.stderr.endswith("\n") else "\n",
            file=sys.stderr,
            flush=True,
        )
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode,
            cmd,
            output=redact_text(completed.stdout or ""),
            stderr=redact_text(completed.stderr or ""),
        )
    return completed


def log_accelerator_quota() -> None:
    """Best-effort print of Kaggle GPU/TPU weekly quota (``kaggle quota``)."""
    completed = run_cmd(["kaggle", "quota"], check=False)
    if completed.returncode != 0:
        print(
            "Warning: unable to query Kaggle accelerator quota",
            file=sys.stderr,
            flush=True,
        )


def _is_gpu_session_limit(text: str) -> bool:
    lowered = text.lower()
    return "maximum batch gpu session" in lowered or "gpu session count" in lowered


def push_was_rejected(output: str) -> bool:
    """Return True when the Kaggle CLI reported a push failure but exited 0."""
    return "kernel push error" in output.lower()


def write_kernel_metadata(
    *,
    staging_dir: Path,
    owner: str,
    slug: str,
    title: str,
    code_file: Path,
    dataset_sources: list[str],
    timeout_seconds: int,
    machine_shape: str,
    push_retries: int = 25,
    push_retry_seconds: int = 120,
) -> tuple[str, str]:
    run_cmd(["kaggle", "kernels", "init", "-p", str(staging_dir)])
    metadata_path = staging_dir / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if "/" in slug:
        resolved_id = slug
    else:
        raw_id = str(metadata.get("id", ""))
        inferred = raw_id.split("/", 1)[0].strip() if "/" in raw_id else ""
        resolved_owner = owner.strip() or (
            inferred if inferred and "INSERT_" not in inferred and "YOUR_" not in inferred else ""
        )
        if not resolved_owner:
            raise SystemExit(
                f"Cannot infer Kaggle kernel owner from initialized metadata "
                f"id={raw_id!r}; pass --owner or an explicit 'owner/slug' via --slug."
            )
        resolved_id = f"{resolved_owner}/{slug}"
    metadata["id"] = resolved_id
    metadata["title"] = title
    metadata["code_file"] = str(code_file.resolve())
    metadata["language"] = "python"
    metadata["kernel_type"] = "script"
    metadata["is_private"] = True
    metadata["enable_gpu"] = True
    metadata["enable_tpu"] = False
    metadata["enable_internet"] = True
    metadata["dataset_sources"] = dataset_sources
    if machine_shape:
        metadata["machine_shape"] = machine_shape
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    push_cmd = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
    if timeout_seconds > 0:
        push_cmd.extend(["--timeout", str(timeout_seconds)])

    attempts = max(int(push_retries), 1)
    retry_wait = max(int(push_retry_seconds), 1)
    last: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, attempts + 1):
        last = run_cmd(push_cmd, check=False)
        combined = f"{last.stdout or ''}\n{last.stderr or ''}"
        hit_limit = _is_gpu_session_limit(combined)
        if last.returncode == 0 and not hit_limit:
            return resolved_id, combined
        if hit_limit and attempt < attempts:
            print(
                f"GPU session limit hit (attempt {attempt}/{attempts}); retrying in {retry_wait}s",
                flush=True,
            )
            time.sleep(retry_wait)
            continue
        if hit_limit:
            raise SystemExit(f"Kaggle GPU session limit still hit after {attempts} attempts")
        raise subprocess.CalledProcessError(
            last.returncode or 1,
            push_cmd,
            output=redact_text(last.stdout or ""),
            stderr=redact_text(last.stderr or ""),
        )
    if last is None:
        raise RuntimeError("Kaggle kernel push loop exited without executing any attempt")
    raise subprocess.CalledProcessError(
        last.returncode or 1,
        push_cmd,
        output=redact_text(last.stdout or ""),
        stderr=redact_text(last.stderr or ""),
    )


def _extract_status_text(status: str) -> str:
    lowered = status.lower()
    match = _STATUS_TOKEN_RE.search(lowered)
    if match is not None:
        return match.group(1)
    return lowered


def advance_kernel_wait(
    status: str,
    *,
    saw_active: bool,
    stale_elapsed: int,
    fetch_seconds: int,
    stale_complete_seconds: int = _STALE_COMPLETE_SECONDS,
) -> tuple[str | None, bool, int]:
    """Advance one status poll.

    Returns ``(terminal, saw_active, stale_elapsed)``. ``terminal`` is
    ``complete``, ``error``, ``cancel``, or ``stale`` when waiting should stop,
    and ``None`` while the run has not finished.
    """
    state_text = _extract_status_text(status)
    if any(marker in state_text for marker in _ACTIVE_STATUS_MARKERS):
        return None, True, 0
    terminal: str | None = None
    if "error" in state_text or "fail" in state_text:
        terminal = "error"
    elif "cancel" in state_text:
        terminal = "cancel"
    elif "complete" in state_text:
        terminal = "complete"
    if terminal is not None:
        if saw_active:
            return terminal, True, 0
        stale_elapsed += max(fetch_seconds, 1)
        if stale_elapsed >= stale_complete_seconds:
            return "stale", False, stale_elapsed
        return None, False, stale_elapsed
    return None, saw_active, stale_elapsed


def download_and_dump_kernel_logs(slug: str, output_dir: Path) -> tuple[list[Path], str]:
    """Download kernel outputs into *output_dir*, print redacted logs, return parsed text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.rglob("*.log"):
        old.unlink(missing_ok=True)
    run_cmd(["kaggle", "kernels", "output", slug, "-p", str(output_dir)], check=False)
    log_files = sorted(output_dir.rglob("*.log"))
    parsed_chunks: list[str] = []
    for log_path in log_files:
        parsed = parse_kaggle_log(log_path.read_text(encoding="utf-8", errors="replace"))
        parsed_chunks.append(parsed)
        print(f"::group::Kaggle kernel log ({log_path.name})")
        print(redact_text(parsed))
        print("::endgroup::")
    return log_files, "\n".join(parsed_chunks)


def wait_for_kernel(
    slug: str,
    *,
    fetch_seconds: int,
    timeout_seconds: int = _DEFAULT_WAIT_TIMEOUT_SECONDS,
    max_poll_failures: int = _MAX_CONSECUTIVE_POLL_FAILURES,
    active_state: list[bool] | None = None,
) -> str:
    saw_active = False
    stale_elapsed = 0
    poll_failures = 0
    last_status = ""
    sleep_s = max(int(fetch_seconds), 1)
    deadline = time.monotonic() + float(timeout_seconds) if timeout_seconds > 0 else None

    def _finish(result: str) -> str:
        if active_state is not None:
            active_state.append(saw_active)
        return result

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            note = f" (last status: {last_status})" if last_status else ""
            print(
                f"Kaggle kernel wait timed out after {timeout_seconds}s{note}.",
                file=sys.stderr,
                flush=True,
            )
            return _finish("timeout")
        completed = run_cmd(["kaggle", "kernels", "status", slug], check=False)
        status = (completed.stdout or "").strip() or (completed.stderr or "").strip()
        if completed.returncode != 0:
            poll_failures += 1
            print(
                f"Transient status poll failure ({poll_failures}/{max_poll_failures}, "
                f"rc={completed.returncode})",
                file=sys.stderr,
                flush=True,
            )
            if poll_failures >= max_poll_failures:
                return _finish("error")
        else:
            poll_failures = 0
            if status:
                last_status = status
            decision, saw_active, stale_elapsed = advance_kernel_wait(
                status,
                saw_active=saw_active,
                stale_elapsed=stale_elapsed,
                fetch_seconds=sleep_s,
            )
            if decision == "stale":
                print(
                    "Kernel never left previous terminal status after push; "
                    "refusing the previous log.",
                    file=sys.stderr,
                    flush=True,
                )
                return _finish(decision)
            if decision is not None:
                return _finish(decision)
            if not saw_active and stale_elapsed > 0:
                print(
                    "Kernel status is still terminal from a previous run; "
                    "waiting for the new push to start.",
                    flush=True,
                )

        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            time.sleep(min(float(sleep_s), remaining))
        else:
            time.sleep(sleep_s)


class _SignalCancelError(BaseException):
    """Raised internally when SIGINT/SIGTERM interrupts kernel waiting."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"interrupted by signal {signum}")
        self.signum = signum


def cancel_kaggle_kernel(slug: str, *, reason: str) -> bool:
    """Release a queued or running batch GPU slot by deleting the ephemeral CI kernel.

    The ``kaggle`` CLI does not expose a session-ID cancel subcommand for
    ``kernels push`` runs; deleting the private CI slug with ``--yes`` cancels
    the queued/running session and frees Kaggle's 2-session batch GPU cap.
    """
    print(
        f"Cancelling/deleting Kaggle kernel {slug!r} ({reason})...",
        file=sys.stderr,
        flush=True,
    )
    try:
        completed = run_cmd(["kaggle", "kernels", "delete", slug, "--yes"], check=False)
    except OSError as exc:
        print(
            f"Failed to invoke kaggle kernels delete for {slug!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False
    if completed.returncode != 0:
        print(
            f"Warning: kaggle kernels delete {slug!r} exited with code {completed.returncode}",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def _clear_active_kernel_file(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="")
    parser.add_argument("--slug", required=True)
    parser.add_argument(
        "--slug-suffix",
        default="",
        help="Appended to --slug and --title (optional suite/run label)",
    )
    parser.add_argument("--title", required=True)
    parser.add_argument("--code-file", default=".github/scripts/kaggle_gpu_runner.py")
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--fetch-seconds", type=int, default=_DEFAULT_FETCH_SECONDS)
    parser.add_argument("--timeout-seconds", type=int, default=_DEFAULT_WAIT_TIMEOUT_SECONDS)
    parser.add_argument("--push-retries", type=int, default=25)
    parser.add_argument("--push-retry-seconds", type=int, default=120)
    parser.add_argument("--expected-stamp", default="")
    parser.add_argument("--stamp-prefix", default="KAGGLE_CI")
    parser.add_argument("--log-dir", default="/tmp/kaggle-kernel-log")
    parser.add_argument(
        "--machine-shape",
        default="NvidiaTeslaT4",
        help="Kaggle GPU type (T4 required; P100 sm_60 is incompatible with current torch)",
    )
    parser.add_argument(
        "--active-kernel-file",
        default="",
        help="Optional path storing the active Kaggle kernel id for CI fallback cleanup.",
    )
    parser.add_argument(
        "--cleanup-after-run",
        action="store_true",
        help="Delete the ephemeral CI kernel after logs are downloaded.",
    )
    parser.add_argument(
        "--cancel-on-timeout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete the CI kernel on timeout or interruption to release the GPU slot.",
    )
    args = parser.parse_args()

    suffix = str(args.slug_suffix or "").strip().strip("-")
    slug = f"{args.slug}-{suffix}" if suffix else args.slug
    title = f"{args.title}-{suffix}" if suffix else args.title
    active_file = Path(args.active_kernel_file) if str(args.active_kernel_file).strip() else None

    code_file = Path(args.code_file)
    if not code_file.is_file():
        raise SystemExit(f"Kernel code file not found: {code_file}")

    log_accelerator_quota()

    datasets = list(dict.fromkeys(args.dataset))
    with tempfile.TemporaryDirectory(prefix="kaggle-kernel-push-") as staging_tmp:
        staging = Path(staging_tmp)
        staged_code = staging / code_file.name
        staged_code.write_text(code_file.read_text(encoding="utf-8"), encoding="utf-8")

        resolved_id, push_output = write_kernel_metadata(
            staging_dir=staging,
            owner=args.owner,
            slug=slug,
            title=title,
            code_file=staged_code,
            dataset_sources=datasets,
            timeout_seconds=args.timeout_seconds,
            machine_shape=args.machine_shape,
            push_retries=args.push_retries,
            push_retry_seconds=args.push_retry_seconds,
        )
    if push_was_rejected(push_output):
        print(
            "Kaggle kernel push was rejected; not treating a previous kernel as this run.",
            file=sys.stderr,
        )
        return 1

    if active_file is not None:
        active_file.parent.mkdir(parents=True, exist_ok=True)
        active_file.write_text(f"{resolved_id}\n", encoding="utf-8")

    prev_handlers: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        raise _SignalCancelError(signum)

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)

    active_state: list[bool] = []
    final_status = "error"
    interrupted_sig: int | None = None
    try:
        final_status = wait_for_kernel(
            resolved_id,
            fetch_seconds=args.fetch_seconds,
            timeout_seconds=args.timeout_seconds,
            active_state=active_state,
        )
    except _SignalCancelError as exc:
        interrupted_sig = exc.signum
        final_status = "signal"
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)

    saw_active = active_state[-1] if active_state else (interrupted_sig is None)

    if interrupted_sig is not None:
        if args.cancel_on_timeout and cancel_kaggle_kernel(
            resolved_id, reason=f"signal {interrupted_sig}"
        ):
            _clear_active_kernel_file(active_file)
        return 128 + interrupted_sig

    log_files: list[Path] = []
    parsed_log = ""
    if final_status != "stale" and saw_active:
        log_files, parsed_log = download_and_dump_kernel_logs(resolved_id, Path(args.log_dir))
        if not log_files:
            print("No Kaggle kernel .log file found", file=sys.stderr)

    should_cancel = args.cancel_on_timeout and (
        final_status == "timeout" or (final_status == "error" and saw_active)
    )
    if should_cancel:
        if cancel_kaggle_kernel(resolved_id, reason=final_status):
            _clear_active_kernel_file(active_file)
    elif args.cleanup_after_run and final_status != "stale":
        if cancel_kaggle_kernel(resolved_id, reason=f"post-{final_status} cleanup"):
            _clear_active_kernel_file(active_file)
    else:
        _clear_active_kernel_file(active_file)

    if final_status != "complete":
        return 1
    if not log_files:
        return 1
    prefix = str(args.stamp_prefix).strip()
    if args.expected_stamp:
        stamp_marker = f"{prefix}_RUN_STAMP={args.expected_stamp}"
        if stamp_marker not in parsed_log:
            print(
                f"Kaggle kernel log missing expected run stamp {stamp_marker!r}",
                file=sys.stderr,
            )
            return 1
        exit_marker = f"{prefix}_EXIT_CODE=0"
        if exit_marker not in parsed_log:
            print(
                f"Kaggle kernel log missing {exit_marker!r}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
