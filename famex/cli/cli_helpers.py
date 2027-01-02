"""CLI helper functions for FAMEX."""

from __future__ import annotations

import contextlib
import math
import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
import numpy as np

from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    NEAR_ZERO_FREQ_CM1,
    STANDARD_TEMPERATURE_K,
    normalize_frequencies_cm1,
)
from famex.backends.constants import DEFAULT_EMBEDDER
from famex.core.exceptions import DownloadError
from famex.core.file_io import atomic_write_json, to_json_safe
from famex.utils.logging import MARK_FAIL, MARK_OK
from famex.utils.path_security import safe_is_file, validate_output_path
from famex.utils.validation import is_finite_number

if TYPE_CHECKING:
    from ase import Atoms

_MAX_SLUG_LEN = 48
_MAX_DISPLAYED_LOW_FREQS = 3

_THERMO_COMPONENT_KEYS = (
    "enthalpy_trans",
    "enthalpy_rot",
    "enthalpy_vib",
    "entropy_trans",
    "entropy_rot",
    "entropy_vib",
    "entropy_elec",
    "entropy_total",
)
_THERMO_METHOD_LABELS = {
    "rrho": "RRHO",
    "grimme": "Grimme qRRHO",
    "truhlar": "Truhlar qRRHO",
}
_THERMO_METHOD_NOTES = {
    "grimme": (
        "Note: G − E uses Grimme qRRHO; harmonic ZPE is folded into "
        "the vibrational enthalpy term (not added again)."
    ),
    "truhlar": (
        "Note: vibrational entropy uses Truhlar qRRHO "
        "(low modes raised to the cutoff); energy/ZPE remain RRHO."
    ),
}
_THERMO_LABEL_WIDTH = 40
_THERMO_DIVIDER = "─" * (_THERMO_LABEL_WIDTH + 12)
_SKIP_JSON_KEYS = frozenset(
    {
        "optimized_atoms",
        "optimization_trajectory",
        "search_path",
        "trajectory",
        "forward_path",
        "backward_path",
        "forward_string",
        "backward_string",
        "conformers",
    }
)


@contextlib.contextmanager
def translate_load_errors() -> Iterator[None]:
    """Translate structure-loading exceptions into Click CLI exceptions."""
    try:
        yield
    except (ImportError, DownloadError, OSError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def iter_frequency_entries(
    freq_analysis: Any,
) -> tuple[bool, list[tuple[int | None, Any]]]:
    """Normalize a single dict or list of frequency analyses into ``(valid, [(idx, item), ...])``."""
    if isinstance(freq_analysis, dict):
        return True, [(None, freq_analysis)]
    if isinstance(freq_analysis, list):
        return True, list(enumerate(freq_analysis))
    return False, []


def parse_kv_pairs(pairs: Sequence[str] | None) -> dict[str, object]:
    """Parse key=value pairs from CLI with strict numeric typing."""
    result: dict[str, object] = {}
    for item in pairs or ():
        if "=" not in item:
            raise click.BadParameter(f"Expected key=value pair, got {item!r}")
        key, value = (part.strip() for part in item.split("=", 1))
        if not key:
            raise click.BadParameter(f"Empty key in pair {item!r}")
        if value.lower() in ("true", "false"):
            coerced: object = value.lower() == "true"
        else:
            try:
                coerced = int(value)
            except ValueError:
                try:
                    parsed_float = float(value)
                except ValueError:
                    coerced = value
                else:
                    if not math.isfinite(parsed_float):
                        raise click.BadParameter(
                            f"Non-finite numeric value for {key!r}: {value!r}"
                        ) from None
                    coerced = parsed_float
        result[key] = coerced
    return result


def input_stem(text: str) -> str:
    """File stem for an existing geometry, or a filesystem-safe SMILES slug."""
    path = Path(text)
    if safe_is_file(path):
        if ".." in path.parts:
            return os.path.splitext(os.path.abspath(path))[0]
        return os.path.splitext(text)[0]
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return (slug or "smiles")[:_MAX_SLUG_LEN]


def load_path_structures(
    structures: tuple[str, ...],
    *,
    embedder: str = DEFAULT_EMBEDDER,
    charge: int | None = None,
    spin: int | None = None,
    overwrite_charge: bool = False,
    overwrite_spin: bool = False,
    remap: bool = False,
    last_only: bool = False,
    embed_kwargs: dict[str, Any] | None = None,
) -> list[Atoms]:
    """Load path endpoints from files, PubChem IDs, or SMILES strings."""
    if not structures:
        raise ValueError("At least one structure must be provided")

    from famex.io.reaction import load_complex
    from famex.io.reaction_align import align_endpoints
    from famex.io.run_output import as_atoms_list

    with translate_load_errors():
        if (
            len(structures) == 1
            and structures[0].lower().endswith((".xyz", ".extxyz"))
            and safe_is_file(structures[0])
        ):
            from famex.core.charge_spin import apply_charge_spin_override
            from famex.io.xyz_io import read_xyz_with_metadata

            try:
                geom_result = read_xyz_with_metadata(structures[0], frame="all")
            except ValueError as exc:
                raise click.BadParameter(
                    f"Failed to read XYZ path structure {structures[0]}: {exc}"
                ) from exc
            atoms_list = as_atoms_list(geom_result)
            if atoms_list is None:
                raise click.BadParameter(f"XYZ path structure {structures[0]} contains no frames")
            if last_only:
                if len(atoms_list) > 1:
                    click.echo(
                        f"Warning: Multi-frame input has {len(atoms_list)} frames; "
                        "IRC strategy uses the last frame",
                        err=True,
                    )
                atoms_list = [atoms_list[-1]]
            for frame in atoms_list:
                apply_charge_spin_override(
                    frame,
                    charge=charge,
                    spin=spin,
                    overwrite_charge=overwrite_charge,
                    overwrite_spin=overwrite_spin,
                )
        else:
            atoms_list = [
                load_complex(
                    (text,),
                    embedder=embedder,
                    charge=charge,
                    spin=spin,
                    overwrite_charge=overwrite_charge,
                    overwrite_spin=overwrite_spin,
                    embed_kwargs=embed_kwargs,
                )
                for text in structures
            ]
        return align_endpoints(atoms_list, remap=remap) if len(atoms_list) >= 2 else atoms_list


def _coerce_frequency_array(frequencies: Any) -> np.ndarray:
    """Coerce a raw 1D frequency sequence to a float/complex ndarray, rejecting bool/None."""
    arr = np.asarray(frequencies)
    items = (
        frequencies
        if isinstance(frequencies, (list, tuple))
        else (arr.flat if arr.dtype == object else ())
    )
    if (
        arr.ndim != 1
        or arr.dtype == np.bool_
        or any(x is None or isinstance(x, bool | np.bool_) for x in items)
    ):
        raise TypeError("Invalid frequency array")
    if arr.dtype != object:
        return arr
    try:
        return np.asarray(arr, dtype=float)
    except (ValueError, TypeError):
        return np.asarray(arr, dtype=complex)


def validate_frequency_analysis(frequency_analysis: Any) -> list[str]:
    """Validate frequency analysis result structure and return list of warnings."""
    if not isinstance(frequency_analysis, dict):
        return [f"Frequency analysis is not a dictionary (got {type(frequency_analysis)})"]

    warnings = [
        f"Missing required key: {key}"
        for key in ("frequencies", "zero_point_energy", "thermodynamic_properties")
        if key not in frequency_analysis
    ]

    frequencies = frequency_analysis.get("frequencies", [])
    if not isinstance(frequencies, (list, tuple, np.ndarray)):
        warnings.append(f"Frequencies should be a list/tuple/ndarray, got {type(frequencies)}")
    else:
        try:
            freq_array = _coerce_frequency_array(frequencies)
            if freq_array.size == 0:
                warnings.append("Frequencies list is empty")
            else:
                if np.any(np.isnan(freq_array)):
                    warnings.append("Frequencies contain NaN values")
                if np.any(np.isinf(freq_array)):
                    warnings.append("Frequencies contain infinite values")
                if np.all(np.abs(freq_array) < NEAR_ZERO_FREQ_CM1):
                    warnings.append(
                        "All frequencies are near zero (may indicate calculation error)"
                    )
        except (ValueError, TypeError):
            warnings.append("Frequencies contain invalid values")

    if "zero_point_energy" in frequency_analysis:
        zpe = frequency_analysis.get("zero_point_energy")
        if zpe is None:
            warnings.append("Zero-point energy is missing")
        elif not is_finite_number(zpe):
            if isinstance(zpe, (float, np.floating)):
                warnings.append("Zero-point energy is NaN or infinite")
            else:
                warnings.append(f"Zero-point energy should be numeric, got {type(zpe)}")

    thermo = frequency_analysis.get("thermodynamic_properties", {})
    if not isinstance(thermo, dict):
        warnings.append(f"Thermodynamic properties should be a dict, got {type(thermo)}")
    elif "temperature" not in thermo:
        warnings.append("Temperature missing from thermodynamic properties")
    return warnings


def _format_thermo_method_label(method: str, freq_cutoff: Any = None) -> str:
    label = _THERMO_METHOD_LABELS.get(method, method or "RRHO")
    if method in {"grimme", "truhlar"} and is_finite_number(freq_cutoff):
        return f"{label} (cutoff={float(freq_cutoff):.0f} cm⁻¹)"
    return label


def _print_thermochemistry_summary(
    *,
    zpe: Any,
    thermo: dict[str, Any],
    free_energy_correction: float | None,
) -> None:
    """Print correction ladder and optional G−E component breakdown."""
    raw_temperature = thermo.get("temperature", STANDARD_TEMPERATURE_K)
    temperature = (
        float(raw_temperature)
        if is_finite_number(raw_temperature) and float(raw_temperature) > 0
        else STANDARD_TEMPERATURE_K
    )
    method = str(thermo.get("method", "rrho") or "rrho")
    method_label = _format_thermo_method_label(method, thermo.get("freq_cutoff"))
    click.echo(f"  Thermochemistry ({temperature:.2f} K, {method_label}):")

    if note := _THERMO_METHOD_NOTES.get(method):
        click.echo(f"    {note}")

    raw_pv = thermo.get("pv_term")
    pv = float(raw_pv) if is_finite_number(raw_pv) else 0.0
    g_corr = (
        float(free_energy_correction)
        if free_energy_correction is not None and is_finite_number(free_energy_correction)
        else None
    )
    entropy_total = thermo.get("entropy_total")

    summary_rows: list[tuple[str, str]] = [
        ("Zero-point energy (ZPE):", f"{float(zpe):.4f} eV" if is_finite_number(zpe) else "N/A")
    ]
    if g_corr is not None and is_finite_number(entropy_total):
        h_minus_e = g_corr + temperature * float(entropy_total)
        summary_rows.extend(
            (
                ("Thermal correction to U (U − E):", f"{h_minus_e - pv:.4f} eV"),
                ("Thermal correction to H (H − E):", f"{h_minus_e:.4f} eV"),
            )
        )
    summary_rows.append(
        ("Thermal correction to G (G − E):", f"{g_corr:.4f} eV" if g_corr is not None else "N/A")
    )
    for label, value in summary_rows:
        click.echo(f"    {label:<{_THERMO_LABEL_WIDTH}}{value}")

    if g_corr is None or not all(
        is_finite_number(thermo.get(key)) for key in _THERMO_COMPONENT_KEYS
    ):
        return

    click.echo(f"\n  G − E breakdown ({temperature:.2f} K, {method_label}):")
    h_trans = float(thermo["enthalpy_trans"])
    breakdown: list[tuple[str, float]] = []
    if method != "grimme" and is_finite_number(zpe):
        breakdown.append(("ZPE", float(zpe)))
    breakdown.extend(
        (
            ("U_trans" if pv > 0.0 else "H_trans", h_trans - pv if pv > 0.0 else h_trans),
            ("H_rot", float(thermo["enthalpy_rot"])),
            (
                "H_vib (incl. ZPE, Grimme qRRHO)" if method == "grimme" else "H_vib (thermal)",
                float(thermo["enthalpy_vib"]),
            ),
        )
    )
    if pv > 0.0:
        breakdown.append(("PV (= kT)", pv))
    breakdown.extend(
        (
            ("−T·S_trans", -temperature * float(thermo["entropy_trans"])),
            ("−T·S_rot", -temperature * float(thermo["entropy_rot"])),
            ("−T·S_vib", -temperature * float(thermo["entropy_vib"])),
            ("−T·S_elec", -temperature * float(thermo["entropy_elec"])),
        )
    )
    for label, val in breakdown:
        click.echo(f"    {label:<{_THERMO_LABEL_WIDTH}}{val:+.4f} eV")
    click.echo(f"    {_THERMO_DIVIDER}")
    click.echo(f"    {'G − E':<{_THERMO_LABEL_WIDTH}}{g_corr:+.4f} eV")


def _echo_frequency_warnings(
    warnings: list[str],
    *,
    header: str = "Warning: Frequency analysis validation issues:",
) -> None:
    if not warnings:
        return
    click.echo(header, err=True)
    for warning in warnings:
        click.echo(f"  - {warning}", err=True)


def print_frequency_summary(
    frequency_analysis: dict[str, Any],
    target: str = "minima",
    *,
    validate: bool = True,
) -> None:
    """Print a formatted summary of frequency analysis results."""
    if not frequency_analysis:
        click.echo("Warning: Frequency analysis dictionary is empty", err=True)
        return

    if validate:
        _echo_frequency_warnings(validate_frequency_analysis(frequency_analysis))

    frequencies = frequency_analysis.get("frequencies", [])
    is_sized_freq = isinstance(frequencies, (list, tuple)) or (
        isinstance(frequencies, np.ndarray) and frequencies.ndim > 0
    )
    n_modes = len(frequencies) if is_sized_freq else 0
    thermo = frequency_analysis.get("thermodynamic_properties", {})
    if not isinstance(thermo, dict):
        thermo = {}
    from famex.analysis.thermodynamics import read_free_energy_correction

    click.echo(f"Frequency analysis completed ({n_modes} modes):")
    _print_thermochemistry_summary(
        zpe=frequency_analysis.get("zero_point_energy"),
        thermo=thermo,
        free_energy_correction=read_free_energy_correction(frequency_analysis),
    )

    click.echo(f"  Status: {_format_frequency_status(frequency_analysis, target)}")

    if is_sized_freq and len(frequencies) > 0:
        try:
            signed = normalize_frequencies_cm1(_coerce_frequency_array(frequencies))
            finite = signed[np.isfinite(signed)]
            real_freqs = [float(f) for f in finite if f > 0.0]
            imaginary_freqs = [float(f) for f in finite if f < -IMAGINARY_MODE_THRESHOLD_CM]
            if real_freqs:
                click.echo(
                    f"  Lowest frequencies: {', '.join(f'{f:.1f}' for f in sorted(real_freqs)[:_MAX_DISPLAYED_LOW_FREQS])} cm⁻¹"
                )
            if imaginary_freqs:
                click.echo(
                    f"  Imaginary frequencies: {', '.join(f'{f:.1f}' for f in sorted(imaginary_freqs))} cm⁻¹"
                )
        except (ValueError, TypeError) as exc:
            click.echo(f"  Warning: Could not display frequencies: {exc}", err=True)


def _format_frequency_status(frequency_analysis: dict[str, Any], target: str) -> str:
    def _count(section_key: str, count_key: str) -> int:
        section = frequency_analysis.get(section_key)
        return int(section.get(count_key, 0)) if isinstance(section, dict) else 0

    is_ts = bool(frequency_analysis.get("is_ts", False))
    is_min = bool(frequency_analysis.get("is_minimum", False))
    if target == "ts":
        n = _count("ts_analysis", "n_imaginary_frequencies")
        return (
            f"{MARK_OK} Valid transition state ({n} imaginary frequency)"
            if is_ts
            else f"{MARK_FAIL} Invalid transition state ({n} imaginary frequencies)"
        )
    if target == "path":
        if is_ts:
            n = _count("ts_analysis", "n_imaginary_frequencies")
            return f"Transition state ({n} imaginary frequency)"
        return f"{MARK_OK} Minimum" if is_min else "Unknown (validation not performed)"
    n = _count("minima_analysis", "n_significant_imaginary_frequencies")
    return (
        f"{MARK_OK} Valid minimum ({n} imaginary frequencies)"
        if is_min
        else f"{MARK_FAIL} Invalid minimum ({n} significant imaginary frequencies)"
    )


def save_results_json(
    results: Any,
    output_path: str | Path,
    *,
    validate_frequency: bool = True,
) -> None:
    """Save complete results dictionary to JSON file atomically."""
    from famex.io.run_output import as_atoms_list, results_json_path

    validated_output = validate_output_path(output_path)
    json_path = results_json_path(validated_output)

    if not isinstance(results, dict):
        raise ValueError(f"Results must be a dictionary, got {type(results)}")

    serializable_results: dict[str, Any] = {}
    for key, value in results.items():
        if key in _SKIP_JSON_KEYS or as_atoms_list(value) is not None:
            continue
        if key == "frequency_analysis" and value is not None:
            valid, entries = iter_frequency_entries(value)
            if not valid:
                click.echo(
                    f"Warning: frequency_analysis is not a dict or list (got {type(value)}), skipping",
                    err=True,
                )
                continue
            if validate_frequency:
                for idx, item in entries:
                    if isinstance(item, dict):
                        suffix = f" for image {idx}" if idx is not None else ""
                        _echo_frequency_warnings(
                            validate_frequency_analysis(item),
                            header=f"Warning: Frequency analysis validation issues{suffix} before saving JSON:",
                        )
        serializable_results[key] = to_json_safe(value)

    if "frequency_analysis" in results and "frequency_analysis" not in serializable_results:
        click.echo(
            "Warning: frequency_analysis was present in results but could not be serialized",
            err=True,
        )

    try:
        written = atomic_write_json(json_path, serializable_results, already_safe=True)
        click.echo(f"Results saved to: {written}")
    except OSError as exc:
        raise OSError(f"Failed to write JSON file to {json_path}: {exc}") from exc


__all__ = [
    "input_stem",
    "iter_frequency_entries",
    "load_path_structures",
    "parse_kv_pairs",
    "print_frequency_summary",
    "save_results_json",
    "translate_load_errors",
    "validate_frequency_analysis",
]
