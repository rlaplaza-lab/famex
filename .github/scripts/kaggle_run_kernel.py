#!/usr/bin/env python3
"""Push a Kaggle GPU kernel, wait for completion, and report parsed logs."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

_REDACT_PATTERNS = (
    re.compile(r"KGAT_[A-Za-z0-9_-]+"),
    re.compile(r"hf_[A-Za-z0-9_-]+"),
    re.compile(
        r"(?i)(api[_-]?token|access[_-]?token|kaggle[_-]?key|hf[_-]?token|"
        r"hugging[_-]?face[_-]?hub[_-]?token)\s*[:=]\s*\S+"
    ),
)


def redact_text(text: str) -> str:
    redacted = text
    for pattern in _REDACT_PATTERNS:
        redacted = pattern.sub("***", redacted)
    return redacted


def parse_kaggle_log(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    entries: list[dict] = []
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
            while idx < len(text) and text[idx] in ", \n\r\t":
                idx += 1
            if idx >= len(text):
                break
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                return text
            if isinstance(obj, dict):
                entries.append(obj)
            idx = end

    if not entries:
        return text

    chunks: list[str] = []
    for entry in entries:
        data = entry.get("data")
        if isinstance(data, str):
            chunks.append(data)
    return "".join(chunks) if chunks else text


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.stdout:
        print(
            redact_text(completed.stdout),
            end="" if completed.stdout.endswith("\n") else "\n",
        )
    if completed.stderr:
        print(
            redact_text(completed.stderr),
            end="" if completed.stderr.endswith("\n") else "\n",
            file=sys.stderr,
        )
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode, cmd, output=completed.stdout, stderr=completed.stderr
        )
    return completed


def _is_gpu_session_limit(text: str) -> bool:
    lowered = text.lower()
    return "maximum batch gpu session" in lowered or "gpu session count" in lowered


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
    push_retries: int = 30,
    push_retry_seconds: int = 120,
) -> str:
    run_cmd(["kaggle", "kernels", "init", "-p", str(staging_dir)])
    metadata_path = staging_dir / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw_owner = str(metadata.get("id", "")).split("/")[0].strip()
    resolved_owner = owner.strip() or (
        raw_owner
        if raw_owner and "INSERT_" not in raw_owner and "YOUR_" not in raw_owner
        else "rlaplaza"
    )
    full_slug = f"{resolved_owner}/{slug}"
    metadata["id"] = full_slug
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

    # Kaggle caps concurrent batch GPU sessions at 2. Retry when another
    # famex/scgo kernel (or a cancelled CI leftover) still holds a slot.
    # Note: newer kaggle CLIs may print the limit error and still exit 0.
    last: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, push_retries + 1):
        last = run_cmd(push_cmd, check=False)
        combined = f"{last.stdout or ''}\n{last.stderr or ''}"
        hit_limit = _is_gpu_session_limit(combined)
        if last.returncode == 0 and not hit_limit:
            return full_slug
        if hit_limit and attempt < push_retries:
            print(
                f"GPU session limit hit (attempt {attempt}/{push_retries}); "
                f"retrying in {push_retry_seconds}s",
                flush=True,
            )
            time.sleep(push_retry_seconds)
            continue
        if hit_limit:
            raise SystemExit(f"Kaggle GPU session limit still hit after {push_retries} attempts")
        raise subprocess.CalledProcessError(
            last.returncode or 1, push_cmd, output=last.stdout, stderr=last.stderr
        )
    if last is None:
        raise RuntimeError(f"Kernel push did not execute any attempts: {push_cmd}")
    raise subprocess.CalledProcessError(
        last.returncode or 1, push_cmd, output=last.stdout, stderr=last.stderr
    )


def download_kernel_log(slug: str, output_dir: Path) -> Path | None:
    if output_dir.exists():
        for old_log in output_dir.rglob("*.log"):
            old_log.unlink(missing_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(["kaggle", "kernels", "output", slug, "-p", str(output_dir)], check=False)
    log_files = sorted(output_dir.glob("*.log"))
    if not log_files:
        log_files = sorted(output_dir.rglob("*.log"))
    return log_files[0] if log_files else None


_KERNEL_STATUS_TOKEN_RE = re.compile(
    r"""(?:has\s+status|status\s*[:=])\s*["']?([a-z0-9_.-]+)["']?""",
    re.IGNORECASE,
)


def _classify_kernel_status_output(stdout: str) -> str | None:
    lowered = stdout.strip().lower()
    if not lowered:
        return None
    match = _KERNEL_STATUS_TOKEN_RE.search(lowered)
    token = match.group(1) if match is not None else lowered
    if "complete" in token:
        return "complete"
    if "cancel" in token:
        return "cancel"
    if "error" in token or "fail" in token:
        return "error"
    return None


def wait_for_kernel(
    slug: str,
    *,
    fetch_seconds: int,
    timeout_seconds: int = 10800,
    max_cli_errors: int = 5,
    expected_stamp: str = "",
    log_dir: Path | None = None,
) -> tuple[str, Path | None, str]:
    deadline = time.monotonic() + timeout_seconds if timeout_seconds > 0 else None
    consecutive_cli_errors = 0
    # Give Kaggle's async worker transition a brief grace window after `kernels push`
    # so we do not immediately observe the previous kernel version's terminal status.
    initial_grace = max(5, min(fetch_seconds, 15))
    time.sleep(initial_grace)
    stale_status_polls = 0

    def _fetch_parsed_log() -> tuple[Path | None, str]:
        final_log = download_kernel_log(slug, log_dir) if log_dir is not None else None
        parsed = (
            parse_kaggle_log(final_log.read_text(encoding="utf-8", errors="replace"))
            if final_log is not None
            else ""
        )
        return final_log, parsed

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            print(
                f"Timed out waiting for Kaggle kernel {slug!r} after {timeout_seconds}s",
                file=sys.stderr,
                flush=True,
            )
            return "timeout", *_fetch_parsed_log()

        completed = run_cmd(["kaggle", "kernels", "status", slug], check=False)
        if completed.returncode != 0:
            consecutive_cli_errors += 1
            print(
                f"Transient Kaggle CLI status failure ({consecutive_cli_errors}/{max_cli_errors})",
                file=sys.stderr,
                flush=True,
            )
            if consecutive_cli_errors >= max_cli_errors:
                return "error", *_fetch_parsed_log()
        else:
            consecutive_cli_errors = 0
            status_stdout = (completed.stdout or "").strip()
            terminal = _classify_kernel_status_output(status_stdout)
            if terminal is not None:
                final_log, parsed = _fetch_parsed_log()
                if (
                    expected_stamp
                    and f"FAMEX_KAGGLE_RUN_STAMP={expected_stamp}" not in parsed
                    and stale_status_polls < 8
                ):
                    stale_status_polls += 1
                    print(
                        f"Kernel reported {terminal!r} with stale log (missing run stamp "
                        f"{expected_stamp!r}, retry {stale_status_polls}/8); waiting for new run...",
                        flush=True,
                    )
                else:
                    return terminal, final_log, parsed

        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            time.sleep(min(fetch_seconds, remaining))
        else:
            time.sleep(fetch_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="rlaplaza")
    parser.add_argument("--slug", default="famexgpuci")
    parser.add_argument(
        "--slug-suffix",
        default="",
        help="Appended to --slug and --title (e.g. 'mace' → famexgpuci-mace)",
    )
    parser.add_argument("--title", default="FamexGpuCI")
    parser.add_argument("--code-file", default=".github/scripts/kaggle_gpu_runner.py")
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--fetch-seconds", type=int, default=15)
    parser.add_argument("--timeout-seconds", type=int, default=10800)
    parser.add_argument("--push-retries", type=int, default=30)
    parser.add_argument("--push-retry-seconds", type=int, default=120)
    parser.add_argument("--expected-stamp", default="")
    parser.add_argument("--log-dir", default="/tmp/kaggle-kernel-log")
    parser.add_argument(
        "--machine-shape",
        default="NvidiaTeslaT4",
        help="Kaggle GPU type (T4 required; P100 sm_60 is incompatible with cu124 torch)",
    )
    args = parser.parse_args()

    suffix = str(args.slug_suffix or "").strip().strip("-")
    slug = f"{args.slug}-{suffix}" if suffix else args.slug
    title = f"{args.title}-{suffix}" if suffix else args.title

    code_file = Path(args.code_file)
    if not code_file.is_file():
        raise SystemExit(f"Kernel code file not found: {code_file}")

    staging = Path("/tmp/kaggle-kernel-push")
    staging.mkdir(parents=True, exist_ok=True)
    staged_code = staging / code_file.name
    staged_code.write_text(code_file.read_text(encoding="utf-8"), encoding="utf-8")

    datasets = list(dict.fromkeys(args.dataset or ["rlaplaza/famexcisrc"]))
    full_slug = write_kernel_metadata(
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

    log_dir = Path(args.log_dir)
    final_status, log_path, parsed_log = wait_for_kernel(
        full_slug,
        fetch_seconds=args.fetch_seconds,
        timeout_seconds=args.timeout_seconds,
        expected_stamp=args.expected_stamp,
        log_dir=log_dir,
    )
    if log_path is not None:
        print(f"::group::Kaggle kernel log ({log_path.name})")
        print(redact_text(parsed_log))
        print("::endgroup::")
    else:
        print("No Kaggle kernel .log file found", file=sys.stderr)
        return 1

    if final_status != "complete":
        return 1
    if args.expected_stamp and f"FAMEX_KAGGLE_RUN_STAMP={args.expected_stamp}" not in parsed_log:
        print(
            f"Kaggle kernel log missing expected run stamp {args.expected_stamp!r}",
            file=sys.stderr,
        )
        return 1
    if "FAMEX_KAGGLE_EXIT_CODE=0" not in parsed_log:
        print("Kaggle kernel runner did not report FAMEX_KAGGLE_EXIT_CODE=0", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
