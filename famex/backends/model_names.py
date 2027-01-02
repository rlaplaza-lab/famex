"""Centralized backend model-name defaults, alias tables, and canonicalization."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

from famex.backends.constants import (
    BACKEND_AIMNET2,
    BACKEND_MACE,
    BACKEND_MOCK,
    BACKEND_ORB,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_TBLITE,
    BACKEND_UMA,
    DEFAULT_AIMNET2_MODEL,
    DEFAULT_MACE_MODEL,
    DEFAULT_MACE_SIZE,
    DEFAULT_MODELS,
    DEFAULT_MULTIPLICITY,
    DEFAULT_ORB_MODEL,
    DEFAULT_PET_MODEL,
    DEFAULT_PET_VERSION,
    DEFAULT_PYSCF_MODEL,
    DEFAULT_TBLITE_INITIAL_GUESS,
    normalize_backend_name,
)
from famex.utils.logging import VERBOSE_DEBUG_LEVEL
from famex.utils.path_security import safe_is_file, validate_optional_model_path
from famex.utils.validation import clean_optional_str, optional_int

_MACE_MP_SIZES: frozenset[str] = frozenset(
    {
        "small",
        "medium",
        "large",
        "small-0b",
        "medium-0b",
        "small-0b2",
        "medium-0b2",
        "large-0b2",
        "medium-0b3",
        "medium-mpa-0",
        "medium-omat-0",
        "mh-0",
        "mh-1",
    }
)
_MACE_OFF_SIZES: frozenset[str] = frozenset({"small", "medium", "large"})
_MACE_PREFIX_SPECS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("mace-mp-0-", "mp", _MACE_MP_SIZES),
    ("mace-mp-", "mp", _MACE_MP_SIZES),
    ("mace-off23-", "off", _MACE_OFF_SIZES),
    ("mace-off-", "off", _MACE_OFF_SIZES),
)


def parse_mace_model_name(model_name: str | None) -> tuple[str, str | None]:
    """Parse a MACE model identifier into ``(family, size)``."""
    raw = (model_name or "").strip() or DEFAULT_MACE_MODEL
    lowered = raw.lower()

    if lowered in {"mace-omol", "mace-omol-0"}:
        return "omol", None
    if lowered.startswith("mace-omol-") and (variant := lowered.removeprefix("mace-omol-")):
        return "omol", variant
    if lowered in {"mace-mp", "mace-mp-0"}:
        return "mp", DEFAULT_MACE_SIZE
    if lowered in {"mace-off", "mace-off23", "mace-off-23"}:
        return "off", DEFAULT_MACE_SIZE
    for prefix, family, valid_sizes in _MACE_PREFIX_SPECS:
        if lowered.startswith(prefix) and (size := lowered.removeprefix(prefix)) in valid_sizes:
            return family, size

    raise ValueError(
        f"Unknown MACE model '{raw}'. Expected 'mace-omol-0', 'mace-mp-0' "
        "(or 'mace-mp-{small,medium,large}'), or 'mace-off23' "
        "(or 'mace-off-{small,medium,large}')."
    )


# --- Orb ---
_ORB_CANONICAL_NAMES: dict[str, str] = {
    "orb-v3-conservative-omol": "orb-v3-conservative-omol",
    "orb-v3-omol": "orb-v3-conservative-omol",
    "omol": "orb-v3-conservative-omol",
    "orb-v3-conservative-inf-omat": "orb-v3-conservative-inf-omat",
    "orb-v3-omat": "orb-v3-conservative-inf-omat",
    "omat": "orb-v3-conservative-inf-omat",
    "orb-v2": "orb-v2",
    "orbmol-v2": "orbmol-v2",
    "orbmol_v2": "orbmol-v2",
}


def canonicalize_orb_model_name(model_name: str | None) -> str:
    """Resolve an Orb alias to its canonical model name."""
    raw = (model_name or "").strip() or DEFAULT_ORB_MODEL
    if (canonical := _ORB_CANONICAL_NAMES.get(raw.lower())) is None:
        valid = ", ".join(sorted(_ORB_CANONICAL_NAMES))
        raise ValueError(f"Unknown Orb model '{model_name}'. Valid models: {valid}")
    return canonical


# --- AIMNet2 ---
_AIMNET_MODEL_ALIASES: dict[str, str] = {
    "aimnet2": "aimnet2",
    "aimnet2_wb97m": "aimnet2",
    "aimnet2_b973c": "aimnet2_b973c",
    "aimnet2-b973c": "aimnet2_b973c",
    "aimnet2-2025": "aimnet2-2025",
    "aimnet2_2025": "aimnet2-2025",
    "aimnet2-nse": "aimnet2-nse",
    "aimnet2nse": "aimnet2-nse",
    "aimnet2_nse": "aimnet2-nse",
    "aimnet2-rxn": "aimnet2-rxn",
    "aimnet2rxn": "aimnet2-rxn",
    "aimnet2_rxn": "aimnet2-rxn",
}


def canonicalize_aimnet_model_name(model_name: str | None) -> str:
    """Resolve an AIMNet2 model alias for the official ``aimnet`` package."""
    stripped = (model_name or "").strip() or DEFAULT_AIMNET2_MODEL
    return _AIMNET_MODEL_ALIASES.get(stripped.lower(), stripped)


# --- PET ---
def parse_pet_model_name(model_name: str | None) -> tuple[str, str]:
    """Parse FAMEX model_name into UPET ``(model, version)``."""
    raw = (model_name or "").strip()
    if not raw:
        return DEFAULT_PET_MODEL, DEFAULT_PET_VERSION
    if "@" in raw:
        model, version = raw.rsplit("@", 1)
        return (model.strip() or DEFAULT_PET_MODEL), (version.strip() or DEFAULT_PET_VERSION)
    return raw, DEFAULT_PET_VERSION


# --- PySCF ---
_DEFAULT_PYSCF_XC, _DEFAULT_PYSCF_BASIS = DEFAULT_PYSCF_MODEL.split("/", 1)


def parse_pyscf_model_name(model_name: str | None = None) -> tuple[str, str]:
    """Parse ``xc/basis`` (e.g. ``b3lyp-d3bj/def2-svp``) into ``(xc, basis)``."""
    name = (model_name or "").strip() or DEFAULT_PYSCF_MODEL
    if "/" not in name:
        return name or _DEFAULT_PYSCF_XC, _DEFAULT_PYSCF_BASIS
    xc, basis = name.split("/", 1)
    return (xc.strip() or _DEFAULT_PYSCF_XC), (basis.strip() or _DEFAULT_PYSCF_BASIS)


# --- UMA ---
UMA_DFTD3_FUNCTIONALS: frozenset[str] = frozenset({"r2scan", "pbe"})


def normalize_uma_dftd3_functional(dftd3_functional: str | None) -> str | None:
    """Validate and normalize UMA DFT-D3 functional name."""
    if dftd3_functional is None:
        return None
    functional = str(dftd3_functional).strip().lower()
    if functional not in UMA_DFTD3_FUNCTIONALS:
        raise ValueError(
            f"Unsupported dftd3_functional={dftd3_functional!r}. "
            f"Valid options: {sorted(UMA_DFTD3_FUNCTIONALS)}"
        )
    return functional


_PET_CHECKPOINT_SUFFIXES: tuple[str, ...] = (".pt", ".pth", ".ckpt")


def is_pet_checkpoint_spec(candidate: str) -> bool:
    """Return True if ``candidate`` looks like a local PET checkpoint file path."""
    cleaned = candidate.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if os.path.sep in cleaned or "/" in cleaned or lowered.endswith(_PET_CHECKPOINT_SUFFIXES):
        return True
    if lowered.startswith("pet-"):
        return False
    if safe_is_file(cleaned):
        return True
    with contextlib.suppress(ValueError, OSError):
        return Path(cleaned).is_symlink()
    return False


# PySCF verbosity 4 = INFO; FAMEX maps verbosity >= 3 to PySCF INFO (else silent 0).
_PYSCF_VERBOSE_THRESHOLD: int = 3
_PYSCF_LOG_LEVEL: int = 4

TBLITE_EXTRA_KWARGS: frozenset[str] = frozenset(
    {
        "accuracy",
        "electronic_temperature",
        "max_iterations",
        "mixer_damping",
        "electric_field",
        "spin_polarization",
        "solvation",
        "cache_api",
    }
)


def resolve_tblite_verbosity(verbose: int | None) -> int:
    """Map Explorer ``verbose`` >= ``VERBOSE_DEBUG_LEVEL`` to TBLite verbosity (else 0)."""
    return int(verbose) if verbose is not None and int(verbose) >= VERBOSE_DEBUG_LEVEL else 0


def resolve_pyscf_verbosity(verbose: int) -> int:
    """Map FAMEX verbosity >= 3 to PySCF ``mol.verbose = 4``; else silent (0)."""
    return _PYSCF_LOG_LEVEL if int(verbose) >= _PYSCF_VERBOSE_THRESHOLD else 0


def canonicalize_model_name(
    backend: str,
    model_name: str | None,
    *,
    model_path: str | None = None,
    version: str | None = None,
) -> str | None:
    """Return a canonical model key for calculator caching without mutating unknown names."""
    backend_key = normalize_backend_name(backend)
    if backend_key in {BACKEND_TBLITE, BACKEND_UMA, BACKEND_MOCK}:
        return (model_name or "").strip() or DEFAULT_MODELS[backend_key]
    if backend_key == BACKEND_MACE:
        try:
            family, size = parse_mace_model_name(model_name)
        except ValueError:
            return model_name
        return (
            (DEFAULT_MACE_MODEL if size is None else f"mace-omol-{size}")
            if family == "omol"
            else f"mace-{family}-{size}"
        )
    if backend_key == BACKEND_ORB:
        try:
            return canonicalize_orb_model_name(model_name)
        except ValueError:
            return model_name
    if backend_key == BACKEND_AIMNET2:
        return None if model_path is not None else canonicalize_aimnet_model_name(model_name)
    if backend_key == BACKEND_PET:
        if model_path is not None:
            return None
        parsed_model, parsed_version = parse_pet_model_name(model_name)
        effective_version = (
            parsed_version
            if (model_name is not None and "@" in model_name)
            else ((version or "").strip() or DEFAULT_PET_VERSION)
        )
        return f"{parsed_model.strip()}@{effective_version}"
    if backend_key == BACKEND_PYSCF:
        xc, basis = parse_pyscf_model_name(model_name)
        return f"{xc.lower()}/{basis.lower()}"
    return model_name


def normalize_backend_cache_kwargs(
    backend: str,
    model_name: str | None,
    *,
    model_path: str | None,
    default_spin: int | None,
    verbose: int,
    factory_kwargs: dict[str, Any],
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Normalize backend cache key components ``(model_name, model_path, cache_kwargs)``."""
    from famex.core.charge_spin import (
        effective_uma_default_spin,
        normalize_uma_task_name,
        resolve_spin_alias_kwargs,
    )

    backend_key = normalize_backend_name(backend)
    cache_model_path = model_path
    if (
        backend_key == BACKEND_PET
        and cache_model_path is None
        and model_name is not None
        and is_pet_checkpoint_spec(model_name)
    ):
        cache_model_path = model_name.strip()
    if cache_model_path is not None:
        raw_path = os.fspath(cache_model_path)
        validate_optional_model_path(raw_path, must_exist=False)
        cache_model_path = os.path.abspath(os.path.normpath(raw_path))

    cache_kwargs = dict(factory_kwargs)
    for int_key in ("charge", "default_charge", "default_spin"):
        if (val := cache_kwargs.get(int_key)) is not None:
            if (parsed := optional_int(val)) is None:
                raise ValueError(f"Invalid {int_key} value: {val!r}")
            cache_kwargs[int_key] = parsed

    if backend_key == BACKEND_PYSCF:
        cache_kwargs["verbose"] = resolve_pyscf_verbosity(verbose)
        cache_kwargs["density_fit"] = bool(cache_kwargs.get("density_fit", True))
    elif backend_key == BACKEND_TBLITE:
        cache_kwargs["verbose"] = resolve_tblite_verbosity(verbose)
        cache_kwargs.setdefault("initial_guess", DEFAULT_TBLITE_INITIAL_GUESS)
        for key in TBLITE_EXTRA_KWARGS:
            if cache_kwargs.get(key) is None:
                cache_kwargs.pop(key, None)
    elif backend_key == BACKEND_ORB:
        if bool(cache_kwargs.pop("compile_model", False)) and not bool(
            cache_kwargs.pop("needs_hessian", False)
        ):
            cache_kwargs["compile_model"] = True
    elif backend_key == BACKEND_UMA:
        raw_task = cache_kwargs.get("task_name")
        if raw_task is not None and not isinstance(raw_task, str):
            raise TypeError(
                f"UMA task_name must be a string or None, got {type(raw_task).__name__}"
            )
        norm_task = normalize_uma_task_name(raw_task)
        cache_kwargs["task_name"] = norm_task
        raw_spin = cache_kwargs.get("default_spin")
        if raw_spin is None:
            if default_spin is None:
                cache_kwargs["default_spin"] = effective_uma_default_spin(
                    norm_task, DEFAULT_MULTIPLICITY
                )
            elif (spin_arg := optional_int(default_spin)) is None:
                raise ValueError(f"Invalid default_spin value: {default_spin!r}")
            else:
                cache_kwargs["default_spin"] = spin_arg
        if (dftd3 := cache_kwargs.get("dftd3_functional")) is not None:
            if not isinstance(dftd3, str):
                raise TypeError(
                    f"UMA dftd3_functional must be a string or None, got {type(dftd3).__name__}"
                )
            cache_kwargs["dftd3_functional"] = normalize_uma_dftd3_functional(dftd3)

    resolved_mult = resolve_spin_alias_kwargs(cache_kwargs)
    cache_kwargs.pop("spin", None)
    cache_kwargs.pop("multiplicity", None)
    if resolved_mult is not None:
        cache_kwargs["mult"] = resolved_mult

    raw_version = cache_kwargs.pop("version", None) if backend_key == BACKEND_PET else None
    if raw_version is not None and not isinstance(raw_version, str):
        raise TypeError(f"PET version must be a string or None, got {type(raw_version).__name__}")
    cache_model_name = canonicalize_model_name(
        backend_key,
        model_name,
        model_path=cache_model_path,
        version=raw_version,
    )
    return cache_model_name, cache_model_path, cache_kwargs


def backend_model_supports_charge_spin(
    backend: str,
    model_name: str | None = None,
    model_path: str | None = None,
) -> bool:
    """Return True if ``(backend, model_name, model_path)`` consumes net charge and spin."""
    backend_key = normalize_backend_name(backend)
    if backend_key == BACKEND_MACE:
        try:
            return parse_mace_model_name(model_name)[0] == "omol"
        except ValueError:
            return False
    if backend_key == BACKEND_ORB:
        name = (clean_optional_str(model_name) or DEFAULT_ORB_MODEL).lower()
        return "omol" in name or "orbmol" in name
    if backend_key == BACKEND_PET:
        clean_path = clean_optional_str(model_path)
        if clean_path is not None:
            target = Path(clean_path).name.lower()
        else:
            raw_name = clean_optional_str(model_name) or DEFAULT_PET_MODEL
            target = (Path(raw_name).name if is_pet_checkpoint_spec(raw_name) else raw_name).lower()
        return "omol" in target
    return True


def backend_model_supports_open_shell_spin(
    backend: str,
    model_name: str | None = None,
    model_path: str | None = None,
) -> bool:
    """Return True if ``(backend, model_name, model_path)`` models open-shell spin (mult > 1)."""
    if not backend_model_supports_charge_spin(
        backend, model_name=model_name, model_path=model_path
    ):
        return False
    backend_key = normalize_backend_name(backend)
    if backend_key == "so3lr":
        return False
    if backend_key == BACKEND_AIMNET2 and clean_optional_str(model_path) is None:
        lowered = canonicalize_aimnet_model_name(model_name).lower()
        normalized = lowered.replace("_", "-")
        return (
            normalized == "aimnet2-nse"
            or normalized.startswith("aimnet2-nse-")
            or lowered.startswith("aimnet2nse")
        )
    return True


def format_unsupported_charge_spin_warning(
    backend: str,
    *,
    model_name: str | None = None,
    model_path: str | None = None,
    charge: int,
    mult: int,
) -> tuple[str, str]:
    """Return ``(model_label, message)`` for backends/models that ignore net charge or spin."""
    backend_key = normalize_backend_name(backend)
    model_label = (
        clean_optional_str(model_name)
        or clean_optional_str(model_path)
        or DEFAULT_MODELS.get(backend_key, backend)
    )
    msg = (
        f"{backend} model '{model_label}' does not model net charge or spin multiplicity "
        f"(got charge={int(charge)}, mult={int(mult)}); evaluating neutral closed-shell potential."
    )
    return model_label, msg


__all__ = [
    "TBLITE_EXTRA_KWARGS",
    "UMA_DFTD3_FUNCTIONALS",
    "backend_model_supports_charge_spin",
    "backend_model_supports_open_shell_spin",
    "canonicalize_aimnet_model_name",
    "canonicalize_model_name",
    "canonicalize_orb_model_name",
    "format_unsupported_charge_spin_warning",
    "is_pet_checkpoint_spec",
    "normalize_backend_cache_kwargs",
    "normalize_uma_dftd3_functional",
    "parse_mace_model_name",
    "parse_pet_model_name",
    "parse_pyscf_model_name",
    "resolve_pyscf_verbosity",
    "resolve_tblite_verbosity",
]
