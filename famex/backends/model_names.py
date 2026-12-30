"""Centralized backend model-name defaults, alias tables, and canonicalization."""

from __future__ import annotations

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
    DEFAULT_MOCK_MODEL,
    DEFAULT_ORB_MODEL,
    DEFAULT_PET_MODEL,
    DEFAULT_PET_VERSION,
    DEFAULT_PYSCF_MODEL,
    DEFAULT_TBLITE_INITIAL_GUESS,
    DEFAULT_TBLITE_MODEL,
    DEFAULT_UMA_MODEL,
    normalize_backend_name,
)
from famex.utils.logging import VERBOSE_DEBUG_LEVEL
from famex.utils.path_security import safe_is_file, validate_optional_model_path
from famex.utils.validation import optional_int

MACE_MP_SIZES: frozenset[str] = frozenset(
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
MACE_OFF_SIZES: frozenset[str] = frozenset({"small", "medium", "large"})
_MACE_PREFIX_SPECS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("mace-mp-0-", "mp", MACE_MP_SIZES),
    ("mace-mp-", "mp", MACE_MP_SIZES),
    ("mace-off23-", "off", MACE_OFF_SIZES),
    ("mace-off-", "off", MACE_OFF_SIZES),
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
        if lowered.startswith(prefix):
            size = lowered.removeprefix(prefix)
            if size in valid_sizes:
                return family, size

    raise ValueError(
        f"Unknown MACE model '{raw}'. Expected 'mace-omol-0', 'mace-mp-0' "
        "(or 'mace-mp-{small,medium,large}'), or 'mace-off23' "
        "(or 'mace-off-{small,medium,large}')."
    )


# --- Orb ---
ORB_CANONICAL_NAMES: dict[str, str] = {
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

ORB_LOADER_ATTRS: dict[str, str] = {
    "orb-v3-conservative-omol": "orb_v3_conservative_omol",
    "orb-v3-conservative-inf-omat": "orb_v3_conservative_inf_omat",
    "orb-v2": "orb_v2",
    "orbmol-v2": "orbmol_v2",
}


def canonicalize_orb_model_name(model_name: str | None) -> str:
    """Resolve an Orb alias to its canonical model name."""
    raw = (model_name or "").strip() or DEFAULT_ORB_MODEL
    canonical = ORB_CANONICAL_NAMES.get(raw.lower())
    if canonical is None:
        valid = ", ".join(sorted(ORB_CANONICAL_NAMES))
        raise ValueError(f"Unknown Orb model '{model_name}'. Valid models: {valid}")
    return canonical


# --- AIMNet2 ---
AIMNET_MODEL_ALIASES: dict[str, str] = {
    "aimnet2": "aimnet2",
    "aimnet2_wb97m": "aimnet2",
    "aimnet2_b973c": "aimnet2_b973c",
    "aimnet2-b973c": "aimnet2_b973c",
    "aimnet2-2025": "aimnet2-2025",
    "aimnet2_2025": "aimnet2-2025",
    "aimnet2-nse": "aimnet2-nse",
    "aimnet2nse": "aimnet2-nse",
    "aimnet2-rxn": "aimnet2-rxn",
    "aimnet2rxn": "aimnet2-rxn",
    "aimnet2_rxn": "aimnet2-rxn",
}


def canonicalize_aimnet_model_name(model_name: str | None) -> str:
    """Resolve an AIMNet2 model alias for the official ``aimnet`` package."""
    stripped = (model_name or "").strip() or DEFAULT_AIMNET2_MODEL
    return AIMNET_MODEL_ALIASES.get(stripped.lower(), stripped)


# --- PET ---
PET_SIZES: frozenset[str] = frozenset({"xs", "s", "m", "l", "xl"})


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
DEFAULT_PYSCF_XC, DEFAULT_PYSCF_BASIS = DEFAULT_PYSCF_MODEL.split("/", 1)


def parse_pyscf_model_name(model_name: str | None = None) -> tuple[str, str]:
    """Parse ``xc/basis`` (e.g. ``b3lyp-d3bj/def2-svp``) into ``(xc, basis)``."""
    name = (model_name or "").strip() or DEFAULT_PYSCF_MODEL
    if "/" not in name:
        return name or DEFAULT_PYSCF_XC, DEFAULT_PYSCF_BASIS
    xc, basis = name.split("/", 1)
    return (xc.strip() or DEFAULT_PYSCF_XC), (basis.strip() or DEFAULT_PYSCF_BASIS)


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


def _is_existing_file_or_link(candidate: str) -> bool:
    if safe_is_file(candidate):
        return True
    try:
        return Path(candidate).is_symlink()
    except (ValueError, OSError):
        return False


def is_pet_checkpoint_spec(candidate: str, *, must_exist: bool = False) -> bool:
    """Return True if ``candidate`` looks like a local PET checkpoint file path."""
    cleaned = candidate.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    looks_like_path = (
        os.path.sep in cleaned or "/" in cleaned or lowered.endswith(_PET_CHECKPOINT_SUFFIXES)
    )
    if not looks_like_path and lowered.startswith("pet-"):
        return False
    if not must_exist and looks_like_path:
        return True
    return _is_existing_file_or_link(cleaned)


_TBLITE_VERBOSE_THRESHOLD: int = VERBOSE_DEBUG_LEVEL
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


def resolve_tblite_verbosity(verbosity: int | None, verbose: int | None) -> int:
    """Resolve effective TBLite verbosity from explicit ``verbosity`` or Explorer ``verbose``."""
    if verbosity is not None:
        return int(verbosity)
    return int(verbose) if verbose is not None and int(verbose) >= _TBLITE_VERBOSE_THRESHOLD else 0


def resolve_pyscf_verbosity(verbose: int) -> int:
    """Map FAMEX verbosity >= 3 to PySCF ``mol.verbose = 4``; else silent (0)."""
    return _PYSCF_LOG_LEVEL if int(verbose) >= _PYSCF_VERBOSE_THRESHOLD else 0


def resolve_orb_compile_model(compile_model: object, needs_hessian: object) -> bool:
    """Return effective Orb ``compile_model`` flag (disabled when analytical Hessians are needed)."""
    return bool(compile_model) and not bool(needs_hessian)


def canonicalize_model_name(
    backend: str,
    model_name: str | None,
    *,
    model_path: str | None = None,
    method: str | None = None,
    version: str | None = None,
) -> str | None:
    """Return a canonical model key for calculator caching without mutating unknown names."""
    backend_key = normalize_backend_name(backend)

    if backend_key == BACKEND_TBLITE:
        return (model_name or "").strip() or (method or "").strip() or DEFAULT_TBLITE_MODEL
    if backend_key == BACKEND_UMA:
        return (model_name or "").strip() or DEFAULT_UMA_MODEL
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
        if model_name is not None and is_pet_checkpoint_spec(model_name):
            return model_name.strip()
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
    if backend_key == BACKEND_MOCK:
        return (model_name or "").strip() or DEFAULT_MOCK_MODEL
    return model_name


def normalize_backend_cache_kwargs(
    backend: str,
    model_name: str | None,
    *,
    model_path: str | None,
    default_spin: int,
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
        validate_optional_model_path(os.fspath(cache_model_path), must_exist=False)
        cache_model_path = os.path.abspath(os.path.normpath(os.fspath(cache_model_path)))

    cache_kwargs = dict(factory_kwargs)
    for int_key in ("charge", "default_charge", "default_spin"):
        if int_key in cache_kwargs and cache_kwargs[int_key] is not None:
            parsed = optional_int(cache_kwargs[int_key])
            if parsed is None:
                raise ValueError(f"Invalid {int_key} value: {cache_kwargs[int_key]!r}")
            cache_kwargs[int_key] = parsed
    if backend_key == BACKEND_PYSCF:
        cache_kwargs["verbose"] = resolve_pyscf_verbosity(verbose)
        cache_kwargs["density_fit"] = bool(cache_kwargs.get("density_fit", True))
    elif backend_key == BACKEND_TBLITE:
        cache_kwargs["verbosity"] = resolve_tblite_verbosity(cache_kwargs.get("verbosity"), verbose)
        if "guess" in cache_kwargs:
            guess_val = cache_kwargs.pop("guess")
            if guess_val is not None:
                cache_kwargs["initial_guess"] = guess_val
        cache_kwargs.setdefault("initial_guess", DEFAULT_TBLITE_INITIAL_GUESS)
        for key in TBLITE_EXTRA_KWARGS:
            if key in cache_kwargs and cache_kwargs[key] is None:
                cache_kwargs.pop(key)
    elif backend_key == BACKEND_ORB:
        if resolve_orb_compile_model(
            cache_kwargs.pop("compile_model", False),
            cache_kwargs.pop("needs_hessian", False),
        ):
            cache_kwargs["compile_model"] = True
    elif backend_key == BACKEND_UMA:
        raw_task = cache_kwargs.get("task_name")
        norm_task = normalize_uma_task_name(raw_task if isinstance(raw_task, str) else None)
        cache_kwargs["task_name"] = norm_task
        spin_arg = cache_kwargs.get("default_spin")
        if spin_arg is None:
            spin_arg = optional_int(default_spin)
            if spin_arg is None:
                raise ValueError(f"Invalid default_spin value: {default_spin!r}")
        cache_kwargs["default_spin"] = effective_uma_default_spin(norm_task, spin_arg)
        if isinstance(cache_kwargs.get("dftd3_functional"), str):
            cache_kwargs["dftd3_functional"] = cache_kwargs["dftd3_functional"].strip().lower()

    resolved_mult = resolve_spin_alias_kwargs(cache_kwargs)
    cache_kwargs.pop("spin", None)
    cache_kwargs.pop("multiplicity", None)
    if resolved_mult is not None:
        cache_kwargs["mult"] = resolved_mult

    raw_method = cache_kwargs.pop("method", None) if backend_key == BACKEND_TBLITE else None
    raw_version = cache_kwargs.pop("version", None) if backend_key == BACKEND_PET else None
    cache_model_name = canonicalize_model_name(
        backend_key,
        model_name,
        model_path=cache_model_path,
        method=raw_method if isinstance(raw_method, str) else None,
        version=raw_version if isinstance(raw_version, str) else None,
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
            family, _ = parse_mace_model_name(model_name)
        except ValueError:
            return False
        return family == "omol"
    if backend_key == BACKEND_ORB:
        name = (model_name or DEFAULT_ORB_MODEL).strip().lower()
        return "omol" in name or "orbmol" in name
    if backend_key == BACKEND_PET:
        target = (model_path or model_name or DEFAULT_PET_MODEL).strip().lower()
        return "omol" in target
    return True


__all__ = [
    "AIMNET_MODEL_ALIASES",
    "DEFAULT_PYSCF_BASIS",
    "DEFAULT_PYSCF_XC",
    "MACE_MP_SIZES",
    "MACE_OFF_SIZES",
    "ORB_CANONICAL_NAMES",
    "ORB_LOADER_ATTRS",
    "PET_SIZES",
    "TBLITE_EXTRA_KWARGS",
    "UMA_DFTD3_FUNCTIONALS",
    "backend_model_supports_charge_spin",
    "canonicalize_aimnet_model_name",
    "canonicalize_model_name",
    "canonicalize_orb_model_name",
    "is_pet_checkpoint_spec",
    "normalize_backend_cache_kwargs",
    "normalize_uma_dftd3_functional",
    "parse_mace_model_name",
    "parse_pet_model_name",
    "parse_pyscf_model_name",
    "resolve_orb_compile_model",
    "resolve_pyscf_verbosity",
    "resolve_tblite_verbosity",
]
