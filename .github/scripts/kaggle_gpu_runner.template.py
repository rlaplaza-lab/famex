#!/usr/bin/env python3
"""Kaggle kernel entry point for FAMEX GPU CI (rendered by kaggle-gpu.yml)."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import tomllib
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

GIT_REF = "__GIT_REF__"
RUN_STAMP = "__RUN_STAMP__"
PYTEST_MARKER = "__PYTEST_MARKER__"
TIMEOUT_SECONDS = "__TIMEOUT_SECONDS__"
MLIP_EXTRA = "__MLIP_EXTRA__"
HF_TOKEN = "__HF_TOKEN__"
CONDA_ENV = "famex-gpu"
# Use /tmp so pytest/pip artifacts are not saved as Kaggle kernel output.
WORKDIR = Path("/tmp/famex")
# Kaggle mounts datasets either at /kaggle/input/<slug> or the newer
# /kaggle/input/datasets/<owner>/<slug>; _resolve_dataset_dir() probes for
# whichever layout this kernel actually got.
DATASET_OWNER = "rlaplaza"
DATASET_SLUG = "famexcisrc"
DATASET_INPUT = Path("/kaggle/input") / DATASET_SLUG
SOURCE_ARCHIVE = "famex-src.tar.gz"
_TIMEOUT_CLEANUP_MARGIN_SECONDS = 120
_TERM_GRACE_SECONDS = 10.0

# Map CI suite names to famex optional-dependency extras in pyproject.toml.
_SUITE_TO_EXTRA: dict[str, str] = {
    "aimnet2": "aimnet",
    "mace": "mace",
    "orb": "orb",
    "pet": "pet",
    "uma": "uma",
}
# Suites that benefit from optional TorchSim packed-batching verification.
_TORCHSIM_SUITES = frozenset({"mace", "orb", "pet", "uma"})


def log(message: str) -> None:
    print(message, flush=True)


def run(
    cmd: list[str], *, cwd: str | Path | None = None, env: dict[str, str] | None = None
) -> None:
    log("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


def _log_kaggle_inputs() -> None:
    inputs_root = Path("/kaggle/input")
    if not inputs_root.is_dir():
        log("No /kaggle/input directory mounted")
        return
    log("Kaggle input mounts:")
    for path in sorted(inputs_root.rglob("*")):
        if path.is_file():
            log(f"  {path} ({path.stat().st_size} bytes)")


def _conda_exe() -> str | None:
    """Return a usable conda executable, or ``None`` when conda is unavailable.

    Kaggle's default GPU image ships a plain CPython at
    ``/usr/local/lib/python3.12`` with no conda; the newer GPU runtimes in
    particular omit conda entirely. Callers must fall back to the system
    interpreter when this returns ``None``.
    """
    for candidate in (
        os.environ.get("CONDA_EXE", ""),
        "/opt/conda/bin/conda",
        shutil.which("conda") or "",
    ):
        if candidate and (candidate == "conda" or os.path.isfile(candidate)):
            return candidate
    return None


def _conda_python() -> list[str]:
    conda = _conda_exe()
    if conda is None:
        raise RuntimeError("conda required for conda Python path but not found")
    conda_env = os.environ.copy()
    conda_env["CONDA_PLUGINS_AUTO_ACCEPT_TOS"] = "yes"
    for tos_cmd in (
        [
            conda,
            "tos",
            "accept",
            "--override-channels",
            "--channel",
            "https://repo.anaconda.com/pkgs/main",
        ],
        [
            conda,
            "tos",
            "accept",
            "--override-channels",
            "--channel",
            "https://repo.anaconda.com/pkgs/r",
        ],
    ):
        subprocess.run(tos_cmd, env=conda_env, check=False)
    run([conda, "create", "-y", "-n", CONDA_ENV, "python=3.12"], env=conda_env)
    return [conda, "run", "--no-capture-output", "-n", CONDA_ENV, "python"]


def _resolve_python() -> list[str]:
    """Prefer the conda env interpreter; fall back to the system interpreter when conda is absent."""
    if _conda_exe() is not None:
        return _conda_python()
    log(f"conda not found; using system interpreter {sys.executable}")
    return [sys.executable]


def _safe_extractall(tar: tarfile.TarFile, path: Path) -> None:
    # Python 3.12+ (project minimum is 3.11; Kaggle GPU images are 3.12) provides
    # tarfile.data_filter.
    tar.extractall(path=path, filter="data")


def _extract_dataset_archive(archive: Path) -> None:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir(parents=True, exist_ok=True)
    log(f"Extracting bundled source from {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        _safe_extractall(tar, WORKDIR)


def _resolve_dataset_dir() -> Path | None:
    """Locate the mounted CI source dataset regardless of Kaggle's mount layout.

    Kaggle exposes dataset inputs at either ``/kaggle/input/<slug>`` or the
    newer ``/kaggle/input/datasets/<owner>/<slug>``; probe both, then fall back
    to a recursive search so a path-layout change can't silently break source
    discovery (the dataset is published and polled to 'complete' by the
    kaggle-gpu.yml workflow before the kernel launches).
    """
    candidates = [
        DATASET_INPUT,
        Path("/kaggle/input/datasets") / DATASET_OWNER / DATASET_SLUG,
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "pyproject.toml").is_file():
            return cand
    root = Path("/kaggle/input")
    if root.is_dir():
        for match in sorted(root.rglob(DATASET_SLUG)):
            if match.is_dir() and (match / "pyproject.toml").is_file():
                return match
    return None


def _find_dataset_archive() -> Path | None:
    """Locate ``famex-src.tar.gz`` across Kaggle dataset mount layouts."""
    candidates = [
        DATASET_INPUT,
        Path("/kaggle/input/datasets") / DATASET_OWNER / DATASET_SLUG,
    ]
    for cand in candidates:
        direct = cand / SOURCE_ARCHIVE
        if direct.is_file():
            return direct
    root = Path("/kaggle/input")
    if root.is_dir():
        matches = sorted(p for p in root.rglob(SOURCE_ARCHIVE) if p.is_file())
        if matches:
            return matches[0]
    return None


def _dataset_tree_ready() -> bool:
    dataset_dir = _resolve_dataset_dir()
    return dataset_dir is not None and (dataset_dir / "pyproject.toml").is_file()


def _copy_dataset_tree() -> None:
    dataset_dir = _resolve_dataset_dir()
    if dataset_dir is None:
        raise RuntimeError("Bundled dataset directory not found")
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    log(f"Copying bundled source tree from {dataset_dir}")
    shutil.copytree(
        dataset_dir,
        WORKDIR,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        dirs_exist_ok=True,
    )


def _fetch_repo_from_dataset() -> bool:
    archive = _find_dataset_archive()
    if archive is not None:
        _extract_dataset_archive(archive)
        return True
    if _dataset_tree_ready():
        _copy_dataset_tree()
        return True
    return False


def _fetch_repo() -> None:
    if not _fetch_repo_from_dataset():
        raise FileNotFoundError(
            "Kaggle dataset bundle 'rlaplaza/famexcisrc' not found in the kernel "
            "input; the kaggle-gpu.yml workflow publishes and polls it to "
            "'complete' before launching the kernel."
        )
    log("Using CI source bundle from Kaggle dataset input")


def _verify_bundle_stamp() -> None:
    expected = RUN_STAMP.strip()
    if not expected or expected.startswith("__"):
        return
    stamp_file = WORKDIR / ".ci_bundle_stamp.json"
    if not stamp_file.is_file():
        raise RuntimeError(
            f"CI source bundle missing {stamp_file}; dataset version may be stale (expected {expected!r})"
        )
    payload = json.loads(stamp_file.read_text(encoding="utf-8"))
    actual = str(payload.get("run_stamp", ""))
    if actual != expected:
        raise RuntimeError(
            f"Stale Kaggle dataset bundle: expected run_stamp={expected!r}, found {actual!r}"
        )
    log(f"Verified CI source bundle stamp: {actual} (ref={GIT_REF})")


def _numpy_requirement() -> str:
    """Match pyproject.toml so Kaggle uses the same NumPy pin as CI tests."""
    data = tomllib.loads((WORKDIR / "pyproject.toml").read_text(encoding="utf-8"))
    for dep in data["project"]["dependencies"]:
        if dep.startswith("numpy"):
            return dep
    raise RuntimeError("numpy requirement missing from pyproject.toml")


def _install_numpy(py: list[str], pip: list[str]) -> None:
    """Install project NumPy before torch/torchvision (Kaggle base image ships 2.0.x)."""
    spec = _numpy_requirement()
    run([*pip, "install", "--no-cache-dir", spec])


def _install_torch_stack(py: list[str], pip: list[str]) -> None:
    """Install CUDA torch from PyPI (2.13.x satisfies fairchem-core>=2.27 and all suites)."""
    del py
    run([*pip, "install", "--no-cache-dir", "torch>=2.13.0,<2.14", "torchvision"])


def _shadow_broken_system_pkg_resources(py: list[str], pip: list[str]) -> None:
    """Reinstall ``setuptools<81`` only if ``import pkg_resources`` fails in *py*."""
    probe = subprocess.run(
        [*py, "-c", "import pkg_resources"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        log("pkg_resources imports cleanly; no shadowing needed")
        return
    run([*pip, "install", "--no-cache-dir", "--force-reinstall", "setuptools<81"])
    log("Installed setuptools<81 to provide a working pkg_resources")


def _should_skip_dep(dep: str) -> bool:
    """Skip lint/type tooling and torch (already installed from the CUDA index)."""
    skip_prefixes = ("ruff", "mypy", "types-", "pre-commit")
    if dep.startswith(skip_prefixes):
        return True
    return bool(dep.startswith(("torch>", "torch=")))


def _write_torch_constraint(py: list[str]) -> Path:
    """Pin the installed CUDA torch version so suite installs cannot replace it."""
    ver = subprocess.check_output(
        [*py, "-c", "import torch; print(torch.__version__.split('+', 1)[0])"],
        text=True,
    ).strip()
    constraint_file = Path("/tmp/famex-torch-constraint.txt")
    constraint_file.write_text(f"torch=={ver}\n", encoding="utf-8")
    log(f"Pinned pip constraint torch=={ver}")
    return constraint_file


def _python_version(py: list[str]) -> tuple[int, int]:
    """Return ``(major, minor)`` for the target Python interpreter."""
    out = subprocess.check_output(
        [*py, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
        text=True,
    ).strip()
    major, minor = out.split(".", 1)
    return int(major), int(minor)


def _orb_py313_deps(py: list[str]) -> list[str]:
    """Resolve orb-models runtime deps on Python >=3.13, relaxing dm-tree==0.1.8 (no cp313 wheel)."""
    out = subprocess.check_output(
        [
            *py,
            "-c",
            (
                "import importlib.metadata\n"
                "from packaging.requirements import Requirement\n"
                "for raw in importlib.metadata.requires('orb-models') or []:\n"
                "    req = Requirement(raw)\n"
                "    if req.marker and not req.marker.evaluate({'extra': ''}):\n"
                "        continue\n"
                "    name = req.name.lower().replace('_', '-')\n"
                "    if name == 'dm-tree':\n"
                "        print('dm-tree>=0.1.9')\n"
                "    elif name != 'torch':\n"
                "        print(raw)\n"
            ),
        ],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def _pin_installed_packages(
    py: list[str], constraint_file: Path, packages: tuple[str, ...]
) -> None:
    """Append installed versions of sensitive packages to the pip constraint file."""
    out = subprocess.check_output(
        [
            *py,
            "-c",
            (
                "import importlib.metadata\n"
                f"for pkg in {packages!r}:\n"
                "    try:\n"
                "        print(f'{pkg}=={importlib.metadata.version(pkg)}')\n"
                "    except importlib.metadata.PackageNotFoundError:\n"
                "        pass\n"
            ),
        ],
        text=True,
    )
    extra_pins = [line.strip() for line in out.splitlines() if line.strip()]
    if not extra_pins:
        return
    existing = constraint_file.read_text(encoding="utf-8")
    constraint_file.write_text(existing + "\n".join(extra_pins) + "\n", encoding="utf-8")
    log("Added optional-install pip constraints: " + ", ".join(extra_pins))


def _install_famex_suite(py: list[str], pip: list[str], *, mlip_extra: str) -> None:
    """Install famex + one GPU suite (``aimnet2``, ``mace``, ``orb``, ``pet``, or ``uma``)."""
    if mlip_extra not in _SUITE_TO_EXTRA:
        raise SystemExit(
            f"Unsupported MLIP_EXTRA={mlip_extra!r}; expected one of {sorted(_SUITE_TO_EXTRA)}."
        )

    constraint_file = _write_torch_constraint(py)
    constraint_args = ["-c", str(constraint_file)]

    data = tomllib.loads((WORKDIR / "pyproject.toml").read_text(encoding="utf-8"))
    deps = list(data["project"]["dependencies"])
    optional = data["project"]["optional-dependencies"]
    deps.extend(optional["dev"])
    extra_name = _SUITE_TO_EXTRA[mlip_extra]
    deps.extend(optional[extra_name])

    install_deps = [dep for dep in deps if not _should_skip_dep(dep)]

    editable = f".[{extra_name},dev]"
    run([*pip, "install", "--no-cache-dir", "-e", editable, "--no-deps"])

    if mlip_extra == "orb" and _python_version(py) >= (3, 13):
        orb_specs = [dep for dep in install_deps if dep.startswith("orb-models")]
        install_deps = [dep for dep in install_deps if not dep.startswith("orb-models")]
        run([*pip, "install", "--no-cache-dir", "--no-deps", *orb_specs])
        install_deps.extend(_orb_py313_deps(py))

    run([*pip, "install", "--no-cache-dir", *constraint_args, *install_deps])

    if mlip_extra in _TORCHSIM_SUITES:
        _pin_installed_packages(py, constraint_file, ("nvalchemi-toolkit-ops", "dm-tree"))
        log("Attempting optional torch-sim-atomistic install for batching smoke tests")
        ts_proc = subprocess.run(
            [*pip, "install", "--no-cache-dir", *constraint_args, "torch-sim-atomistic"],
            check=False,
        )
        if ts_proc.returncode != 0:
            log("Optional torch-sim-atomistic install skipped due to dependency constraints")

    if mlip_extra == "pet":
        # metatomic-torchsim (pulled by upet) may need vesin skin= from 0.6.0
        run(
            [
                *pip,
                "install",
                "--no-cache-dir",
                "vesin==0.6.0",
                "--force-reinstall",
                "--no-deps",
            ]
        )


def _assert_numpy_version(py: list[str]) -> None:
    """Check installed NumPy against the pyproject pin (PEP 508, incl. patch)."""
    spec = _numpy_requirement()
    run(
        [
            *py,
            "-c",
            (
                "import numpy as np\n"
                "from packaging.requirements import Requirement\n"
                f"spec = {spec!r}\n"
                "req = Requirement(spec)\n"
                "if np.__version__ not in req.specifier:\n"
                "    raise SystemExit(\n"
                "        f'NumPy {np.__version__} does not satisfy {spec!r}'\n"
                "    )\n"
                "print(f'NumPy {np.__version__} satisfies {spec!r}')\n"
            ),
        ]
    )


def _assert_cuda_usable(py: list[str]) -> None:
    run(
        [
            *py,
            "-c",
            (
                "import torch\n"
                "if not torch.cuda.is_available():\n"
                "    raise SystemExit('CUDA required')\n"
                "name = torch.cuda.get_device_name()\n"
                "cap = torch.cuda.get_device_capability()\n"
                "print(f'GPU: {name}, capability sm_{cap[0]}{cap[1]}')\n"
                "if cap[0] < 7:\n"
                "    raise SystemExit(\n"
                "        f'GPU {name} (sm_{cap[0]}{cap[1]}) is incompatible with the '\n"
                "        'installed PyTorch CUDA build; use machine_shape NvidiaTeslaT4'\n"
                "    )\n"
                "torch.ones(1, device='cuda')\n"
                "print('CUDA smoke test passed')\n"
            ),
        ]
    )


def _apply_hf_token(env: dict[str, str]) -> None:
    """Inject HuggingFace token for the uma suite when the workflow provided one."""
    token = HF_TOKEN.strip()
    if not token or token.startswith("__"):
        return
    env["HF_TOKEN"] = token
    env["HUGGING_FACE_HUB_TOKEN"] = token
    log("HuggingFace token configured for UMA weight download")


def _resolve_timeout_seconds() -> int | None:
    """Return internal runner deadline (leaving margin before Kaggle hard kill)."""
    raw = str(TIMEOUT_SECONDS).strip()
    if not raw or raw.startswith("__TIMEOUT_"):
        return None
    total = int(raw)
    if total <= 0:
        return None
    if total > _TIMEOUT_CLEANUP_MARGIN_SECONDS + 60:
        return total - _TIMEOUT_CLEANUP_MARGIN_SECONDS
    return total


def _terminate_process_group(
    proc: subprocess.Popen[str], *, grace_seconds: float = _TERM_GRACE_SECONDS
) -> None:
    """Terminate *proc* and its entire process group (SIGTERM then SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=max(0.0, float(grace_seconds)))
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5.0)


def _run_streaming(
    cmd: list[str],
    env: dict[str, str],
    *,
    timeout_seconds: float | None = None,
) -> int:
    """Run *cmd* in its own process group, tee output, and cancel on timeout/signal."""
    timed_out = threading.Event()
    received_signal: list[int] = []
    term_lock = threading.Lock()

    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    ) as proc:

        def _cancel_proc() -> None:
            with term_lock:
                _terminate_process_group(proc)

        def _on_timeout() -> None:
            timed_out.set()
            log(
                f"ERROR: Kaggle runner hit internal timeout ({timeout_seconds}s); "
                "terminating subprocess group"
            )
            _cancel_proc()

        def _on_signal(signum: int, _frame: Any) -> None:
            received_signal.append(signum)
            log(f"Received signal {signum}; terminating subprocess group")
            _cancel_proc()

        timer: threading.Timer | None = None
        if timeout_seconds is not None and timeout_seconds > 0:
            timer = threading.Timer(float(timeout_seconds), _on_timeout)
            timer.daemon = True
            timer.start()

        prev_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)

        try:
            if proc.stdout is None:
                raise RuntimeError("Subprocess stdout pipe was not opened")
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
            returncode = proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
            _cancel_proc()

    if timed_out.is_set():
        return 124
    if received_signal:
        return 128 + received_signal[0]
    return int(returncode)


def _verify_junit_counts(junit_xml: Path, *, min_collected: int) -> None:
    if not junit_xml.is_file():
        raise RuntimeError(
            f"Expected pytest JUnit XML report at {junit_xml}, but it was not created"
        )
    root = ET.parse(junit_xml).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    total = sum(int(s.attrib.get("tests", "0")) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", "0")) for s in suites)
    failures = sum(int(s.attrib.get("failures", "0")) for s in suites)
    errors = sum(int(s.attrib.get("errors", "0")) for s in suites)
    passed = total - skipped - failures - errors
    log(
        f"Pytest JUnit summary: tests={total}, passed={passed}, "
        f"skipped={skipped}, failures={failures}, errors={errors}"
    )
    if total < min_collected:
        raise RuntimeError(
            f"Pytest collected only {total} tests (< minimum {min_collected}); "
            "a module-level importorskip or collection failure may have dropped tests."
        )
    if passed < 1:
        raise RuntimeError(
            f"Pytest ran 0 passing tests (tests={total}, skipped={skipped}); "
            "backend registration or availability may have silently skipped the suite."
        )


def main() -> int:
    rc = 1
    try:
        if RUN_STAMP and not RUN_STAMP.startswith("__"):
            log(f"KAGGLE_CI_RUN_STAMP={RUN_STAMP}")
        _log_kaggle_inputs()
        _fetch_repo()
        _verify_bundle_stamp()
        os.chdir(WORKDIR)

        py = _resolve_python()
        pip = [*py, "-m", "pip"]
        run([*pip, "install", "--upgrade", "pip"])
        _install_numpy(py, pip)
        _install_torch_stack(py, pip)
        log(f"Installing famex suite={MLIP_EXTRA} for GPU CI")
        _install_famex_suite(py, pip, mlip_extra=MLIP_EXTRA)
        _shadow_broken_system_pkg_resources(py, pip)
        _assert_numpy_version(py)
        _assert_cuda_usable(py)

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # e3nn (pulled by mace-torch) unpickles constants.pt via torch.load;
        # PyTorch >=2.6 defaults weights_only=True and rejects it.
        env.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0")
        if MLIP_EXTRA == "uma":
            _apply_hf_token(env)

        runner_timeout = _resolve_timeout_seconds()
        if runner_timeout is not None:
            log(f"Internal subprocess timeout budget: {runner_timeout}s")

        marker = PYTEST_MARKER.strip()
        is_smoke = "not slow" in marker
        pytest_timeout = "1800" if is_smoke else "3600"
        test_target = "tests/integration/" if is_smoke else "tests/"

        junit_xml = Path("/tmp/kaggle-pytest.xml")
        junit_xml.unlink(missing_ok=True)
        pytest_cmd = [
            *py,
            "-m",
            "pytest",
            test_target,
            "-v",
            "--tb=short",
            "-W",
            "default",
            "-W",
            "error::Warning:famex\\..*",
            f"--timeout={pytest_timeout}",
            f"--junitxml={junit_xml}",
            "--capture=tee-sys",
            "--log-cli-level=INFO",
            "--log-cli-format=%(asctime)s %(levelname)s %(name)s: %(message)s",
            "-rA",
            "--durations=25",
        ]
        if marker:
            pytest_cmd.extend(["-m", marker])

        log("+ " + " ".join(pytest_cmd))
        rc = _run_streaming(pytest_cmd, env, timeout_seconds=runner_timeout)
        if rc == 0:
            if not marker:
                min_collected = 1000
            elif marker == "not slow":
                min_collected = 10
            else:
                min_collected = 1
            _verify_junit_counts(junit_xml, min_collected=min_collected)
        return rc
    except Exception:
        log("FAMEX Kaggle runner failed:")
        log(traceback.format_exc())
        rc = 1
        return 1
    finally:
        log(f"KAGGLE_CI_EXIT_CODE={rc}")


if __name__ == "__main__":
    sys.exit(main())
