"""MACE / e3nn compatibility helpers."""

from __future__ import annotations

from importlib import metadata as importlib_metadata

MACE_BUILT_E3NN_VERSION = "0.4.4"
E3NN_FAIRCHEM_CONFLICT_PREFIXES = ("0.5", "0.6")


def get_e3nn_version() -> str:
    try:
        return importlib_metadata.version("e3nn")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def mace_accepts_installed_e3nn(e3nn_version: str | None = None) -> bool | None:
    """Return whether installed ``mace-torch`` metadata accepts ``e3nn_version``.

    Returns ``None`` when ``mace-torch`` or ``packaging`` metadata is unavailable.
    """
    resolved_e3nn = get_e3nn_version() if e3nn_version is None else e3nn_version
    if resolved_e3nn == "unknown":
        return None
    try:
        reqs = importlib_metadata.requires("mace-torch")
    except importlib_metadata.PackageNotFoundError:
        return None
    if not reqs:
        return None
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version

        ver = Version(resolved_e3nn)
    except (ImportError, ValueError):
        return None

    for raw in reqs:
        try:
            req = Requirement(raw)
        except ValueError:
            continue
        if req.name.lower() != "e3nn":
            continue
        if req.marker is not None and not req.marker.evaluate():
            continue
        if not req.specifier:
            return True
        return ver in req.specifier
    return None


def is_mace_e3nn_error(exc: BaseException) -> bool:
    message = str(exc)
    if "_compiled_main" in message:
        return True
    e3nn_version = get_e3nn_version()
    has_conflict_e3nn = e3nn_version != "unknown" and (
        mace_accepts_installed_e3nn(e3nn_version) is False
        or e3nn_version.startswith(E3NN_FAIRCHEM_CONFLICT_PREFIXES)
    )
    if not has_conflict_e3nn:
        return False
    return any(phrase in message for phrase in ("too many values to unpack", "tensor size"))


def format_mace_e3nn_conflict_message(exc: BaseException, *, hessian: bool = False) -> str:
    option2 = (
        "\n2. Force finite-difference Hessians via force_finite_diff_hessian=True "
        "(or --force-finite-diff-hessian)"
        if hessian
        else "\n2. Use UMA backend instead (compatible with current e3nn)"
    )
    return (
        f"MACE compatibility issue with e3nn versions. "
        f"This MACE installation expects e3nn=={MACE_BUILT_E3NN_VERSION}, but e3nn "
        f"{get_e3nn_version()} is installed. "
        f"This causes serialization format incompatibilities. "
        f"\n\nWorkaround options:"
        f"\n1. Use a separate environment with e3nn=={MACE_BUILT_E3NN_VERSION} for MACE"
        f"{option2}"
        f"\n3. Upgrade mace-torch to a release compatible with e3nn 0.5+"
        f"\n\nOriginal error: {exc}"
    )
