"""CLI helper functions for FAMEX."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeGuard

import click
import numpy as np
from ase import Atoms
from ase.io import read as ase_read

from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV, STANDARD_TEMPERATURE_K
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.core.file_io import write_atoms_safely, write_trajectory_safely
from famex.io.reaction import align_endpoints, load_complex
from famex.io.reaction import load_reaction_endpoints as _load_reaction_endpoints
from famex.io.structure_load import load_atoms_from_path
from famex.io.structure_load import load_structure_or_smiles as _load_structure_or_smiles
from famex.io.xyz_io import read_xyz_with_metadata
from famex.utils.logging import MARK_FAIL, MARK_OK
from famex.utils.path_security import PathSecurityError, validate_output_path


def parse_kv_pairs(pairs: Sequence[str] | None) -> dict[str, object]:
    """Parse key=value pairs from CLI with strict numeric typing."""
    result: dict[str, object] = {}
    for item in pairs or ():
        if "=" not in item:
            raise click.BadParameter(f"Expected key=value pair, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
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


def _path_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def input_stem(text: str) -> str:
    """File stem for an existing geometry, or a filesystem-safe SMILES slug."""
    path = Path(text)
    if _path_is_file(path):
        return os.path.splitext(text)[0]
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return (slug or "smiles")[:48]


def load_structure_or_smiles(text: str, *, embedder: str = "pysmiles") -> Atoms:
    """CLI wrapper around :func:`famex.io.structure_load.load_structure_or_smiles`."""
    try:
        return _load_structure_or_smiles(text, embedder=embedder)
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def load_atoms_from_xyz(path: str | Path) -> Atoms:
    """Load atoms from a structure file (XYZ uses FAMEX metadata-aware I/O)."""
    return load_atoms_from_path(path)


def load_path_structures(
    structures: tuple[str, ...],
    *,
    embedder: str = "pysmiles",
    charge: int = 0,
    spin: int = 1,
) -> list[Atoms]:
    """Load path endpoints from files, PubChem IDs, or SMILES strings.

    One existing XYZ may be a multi-frame trajectory. Exactly two inputs are
    index-matched (and docked when embedded). Three or more inputs are left as
    a path guess with no mapping. A token may join several fragments with ``::``.
    """
    if not structures:
        raise ValueError("At least one structure must be provided")

    if len(structures) == 1 and structures[0].lower().endswith(".xyz"):
        path = Path(structures[0])
        if _path_is_file(path):
            try:
                geom_result = read_xyz_with_metadata(structures[0], frame="all")
            except (OSError, ValueError) as exc:
                raise click.BadParameter(
                    f"Failed to read XYZ path structure {structures[0]}: {exc}"
                ) from exc
            if isinstance(geom_result, list):
                return list(geom_result)
            return [geom_result]

    try:
        atoms_list = [
            load_complex((text,), embedder=embedder, charge=charge, spin=spin)
            for text in structures
        ]
        if len(atoms_list) == 2:
            return align_endpoints(atoms_list)
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    return atoms_list


def load_reaction_endpoints(
    reactants: tuple[str, ...] | list[str],
    products: tuple[str, ...] | list[str] | None = None,
    *,
    embedder: str = "pysmiles",
    charge: int = 0,
    spin: int = 1,
) -> list[Atoms]:
    """CLI wrapper around :func:`famex.io.reaction.load_reaction_endpoints`."""
    try:
        return _load_reaction_endpoints(
            reactants,
            products,
            embedder=embedder,
            charge=charge,
            spin=spin,
        )
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def _coerce_to_atoms(obj: Any) -> Atoms:
    """Best-effort conversion of various result shapes into an ASE Atoms."""
    if isinstance(obj, Atoms):
        return obj
    if isinstance(obj, dict):
        optimized_atoms = obj.get("optimized_atoms")
        if isinstance(optimized_atoms, Atoms):
            return optimized_atoms
    if isinstance(obj, list | tuple) and obj and isinstance(obj[0], Atoms):
        return obj[0]
    if isinstance(obj, str) and os.path.exists(obj):
        result = ase_read(obj)
        if isinstance(result, list):
            if result and isinstance(result[-1], Atoms):
                return result[-1]
            msg = f"No Atoms frames found in {obj!r}"
            raise TypeError(msg)
        if isinstance(result, Atoms):
            return result
    msg = f"Cannot coerce object of type {type(obj)} to ASE Atoms"
    raise TypeError(msg)


def write_atoms(
    atoms: Atoms | list[Atoms] | dict[str, Any] | str,
    out_path: str | Path | None,
) -> str | None:
    """Write atoms or trajectory to a file."""
    if not out_path:
        return None

    path = Path(out_path)
    if isinstance(atoms, list) and atoms and isinstance(atoms[0], Atoms):
        write_trajectory_safely(atoms, path)
        return str(path)

    atoms_obj = _coerce_to_atoms(atoms)
    write_atoms_safely(atoms_obj, path)
    return str(path)


def validate_frequency_analysis(frequency_analysis: Any) -> list[str]:
    """Validate frequency analysis result structure and return list of warnings."""
    warnings = []

    if not isinstance(frequency_analysis, dict):
        warnings.append(f"Frequency analysis is not a dictionary (got {type(frequency_analysis)})")
        return warnings

    required_keys = ["frequencies", "zero_point_energy", "thermodynamic_properties"]
    for key in required_keys:
        if key not in frequency_analysis:
            warnings.append(f"Missing required key: {key}")

    frequencies = frequency_analysis.get("frequencies", [])
    if not isinstance(frequencies, (list, tuple, np.ndarray)):
        warnings.append(f"Frequencies should be a list/tuple/ndarray, got {type(frequencies)}")
    elif len(frequencies) == 0:
        warnings.append("Frequencies list is empty")
    else:
        try:
            freq_array = np.asarray(frequencies)
            if freq_array.dtype == np.bool_:
                warnings.append("Frequencies contain invalid values")
            else:
                if np.any(np.isnan(freq_array)):
                    warnings.append("Frequencies contain NaN values")
                if np.any(np.isinf(freq_array)):
                    warnings.append("Frequencies contain infinite values")
                if np.all(np.abs(freq_array) < 1e-6):
                    warnings.append(
                        "All frequencies are near zero (may indicate calculation error)"
                    )
        except (ValueError, TypeError):
            warnings.append("Frequencies contain invalid values")

    zpe = frequency_analysis.get("zero_point_energy")
    if zpe is None:
        warnings.append("Zero-point energy is missing")
    elif isinstance(zpe, bool | np.bool_) or not isinstance(
        zpe, int | float | np.integer | np.floating
    ):
        warnings.append(f"Zero-point energy should be numeric, got {type(zpe)}")
    elif not math.isfinite(float(zpe)):
        warnings.append("Zero-point energy is NaN or infinite")

    thermo = frequency_analysis.get("thermodynamic_properties", {})
    if not isinstance(thermo, dict):
        warnings.append(f"Thermodynamic properties should be a dict, got {type(thermo)}")
    elif "temperature" not in thermo:
        warnings.append("Temperature missing from thermodynamic properties")

    return warnings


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


_THERMO_LABEL_WIDTH = 40
_THERMO_DIVIDER = "─" * (_THERMO_LABEL_WIDTH + 12)


def _is_finite_number(value: Any) -> TypeGuard[int | float | np.integer | np.floating]:
    if isinstance(value, bool | np.bool_):
        return False
    if not isinstance(value, int | float | np.integer | np.floating):
        return False
    return math.isfinite(float(value))


def _format_thermo_method_label(method: str, freq_cutoff: Any = None) -> str:
    """Human-readable vibrational thermochemistry method label."""
    label = _THERMO_METHOD_LABELS.get(method, method or "RRHO")
    if method in {"grimme", "truhlar"} and _is_finite_number(freq_cutoff):
        return f"{label} (cutoff={float(freq_cutoff):.0f} cm⁻¹)"
    return label


def _format_signed_ev(value: float) -> str:
    return f"{value:+.4f} eV"


def _echo_aligned(label: str, value: str) -> None:
    click.echo(f"    {label:<{_THERMO_LABEL_WIDTH}}{value}")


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
        if _is_finite_number(raw_temperature) and float(raw_temperature) > 0
        else STANDARD_TEMPERATURE_K
    )
    method = str(thermo.get("method", "rrho") or "rrho")
    method_label = _format_thermo_method_label(method, thermo.get("freq_cutoff"))
    click.echo(f"  Thermochemistry ({temperature:.2f} K, {method_label}):")

    if method == "grimme":
        click.echo(
            "    Note: G − E uses Grimme qRRHO; harmonic ZPE is folded into "
            "the vibrational enthalpy term (not added again)."
        )
    elif method == "truhlar":
        click.echo(
            "    Note: vibrational entropy uses Truhlar qRRHO "
            "(low modes raised to the cutoff); energy/ZPE remain RRHO."
        )

    zpe_text = f"{float(zpe):.4f} eV" if _is_finite_number(zpe) else "N/A"
    _echo_aligned("Zero-point energy (ZPE):", zpe_text)

    g_corr = (
        float(free_energy_correction)
        if free_energy_correction is not None and _is_finite_number(free_energy_correction)
        else None
    )
    entropy_total = thermo.get("entropy_total")
    if g_corr is not None and _is_finite_number(entropy_total):
        h_minus_e = g_corr + temperature * float(entropy_total)
        u_minus_e = h_minus_e - GAS_CONSTANT * temperature * J_PER_MOL_TO_EV
        _echo_aligned("Thermal correction to U (U − E):", f"{u_minus_e:.4f} eV")
        _echo_aligned("Thermal correction to H (H − E):", f"{h_minus_e:.4f} eV")
    _echo_aligned(
        "Thermal correction to G (G − E):",
        f"{g_corr:.4f} eV" if g_corr is not None else "N/A",
    )

    if g_corr is None or not all(
        _is_finite_number(thermo.get(key)) for key in _THERMO_COMPONENT_KEYS
    ):
        return

    click.echo()
    click.echo(f"  G − E breakdown ({temperature:.2f} K, {method_label}):")
    h_trans = float(thermo["enthalpy_trans"])
    h_rot = float(thermo["enthalpy_rot"])
    h_vib = float(thermo["enthalpy_vib"])
    pv = GAS_CONSTANT * temperature * J_PER_MOL_TO_EV

    if method == "grimme":
        if _is_finite_number(zpe):
            _echo_aligned("ZPE (harmonic, folded into H_vib)", f"{float(zpe):.4f} eV")
        h_vib_label = "H_vib (incl. ZPE, Grimme qRRHO)"
    else:
        zpe_term = float(zpe) if _is_finite_number(zpe) else 0.0
        _echo_aligned("ZPE", _format_signed_ev(zpe_term))
        h_vib_label = "H_vib (thermal)"

    _echo_aligned("H_trans", _format_signed_ev(h_trans))
    _echo_aligned("H_rot", _format_signed_ev(h_rot))
    _echo_aligned(h_vib_label, _format_signed_ev(h_vib))
    _echo_aligned("PV (= kT)", _format_signed_ev(pv))
    _echo_aligned("−T·S_trans", _format_signed_ev(-temperature * float(thermo["entropy_trans"])))
    _echo_aligned("−T·S_rot", _format_signed_ev(-temperature * float(thermo["entropy_rot"])))
    _echo_aligned("−T·S_vib", _format_signed_ev(-temperature * float(thermo["entropy_vib"])))
    _echo_aligned("−T·S_elec", _format_signed_ev(-temperature * float(thermo["entropy_elec"])))
    click.echo(f"    {_THERMO_DIVIDER}")
    _echo_aligned("G − E", _format_signed_ev(g_corr))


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
    n_modes = len(frequencies) if isinstance(frequencies, (list, tuple, np.ndarray)) else 0
    zpe = frequency_analysis.get("zero_point_energy", 0.0)

    thermo = frequency_analysis.get("thermodynamic_properties", {})
    if not isinstance(thermo, dict):
        thermo = {}
    free_energy_correction = read_free_energy_correction(frequency_analysis)

    click.echo(f"Frequency analysis completed ({n_modes} modes):")
    _print_thermochemistry_summary(
        zpe=zpe,
        thermo=thermo,
        free_energy_correction=free_energy_correction,
    )

    if target == "ts":
        is_ts = frequency_analysis.get("is_ts", False)
        ts_analysis = frequency_analysis.get("ts_analysis", {})
        if not isinstance(ts_analysis, dict):
            ts_analysis = {}
        n_imaginary = ts_analysis.get("n_imaginary_frequencies", 0)
        if is_ts:
            click.echo(
                f"  Status: {MARK_OK} Valid transition state ({n_imaginary} imaginary frequency)"
            )
        else:
            click.echo(
                f"  Status: {MARK_FAIL} Invalid transition state ({n_imaginary} imaginary frequencies)",
            )
    elif target == "path":
        is_minimum = frequency_analysis.get("is_minimum", False)
        is_ts = frequency_analysis.get("is_ts", False)
        if is_ts:
            ts_analysis = frequency_analysis.get("ts_analysis", {})
            if not isinstance(ts_analysis, dict):
                ts_analysis = {}
            n_imaginary = ts_analysis.get("n_imaginary_frequencies", 0)
            click.echo(f"  Status: Transition state ({n_imaginary} imaginary frequency)")
        elif is_minimum:
            click.echo(f"  Status: {MARK_OK} Minimum")
        else:
            click.echo("  Status: Unknown (validation not performed)")
    else:
        is_minimum = frequency_analysis.get("is_minimum", False)
        minima_analysis = frequency_analysis.get("minima_analysis", {})
        if not isinstance(minima_analysis, dict):
            minima_analysis = {}
        n_imaginary = minima_analysis.get("n_significant_imaginary_frequencies", 0)
        if is_minimum:
            click.echo(f"  Status: {MARK_OK} Valid minimum ({n_imaginary} imaginary frequencies)")
        else:
            click.echo(
                f"  Status: {MARK_FAIL} Invalid minimum ({n_imaginary} significant imaginary frequencies)",
            )

    if isinstance(frequencies, (list, tuple, np.ndarray)) and len(frequencies) > 0:
        try:
            real_freqs: list[float] = []
            imaginary_freqs: list[float] = []
            for freq in frequencies:
                if isinstance(freq, bool | np.bool_):
                    raise TypeError("Boolean frequency value")
                imag = float(np.imag(freq))
                real = float(np.real(freq))
                if not (math.isfinite(real) and math.isfinite(imag)):
                    continue
                if imag != 0.0:
                    imaginary_freqs.append(-abs(imag))
                elif real > 0.0:
                    real_freqs.append(real)
                elif real < 0.0:
                    imaginary_freqs.append(real)

            real_freqs.sort()
            imaginary_freqs.sort()

            if real_freqs:
                lowest_real = real_freqs[:3]
                freq_str = ", ".join(f"{f:.1f}" for f in lowest_real)
                click.echo(f"  Lowest frequencies: {freq_str} cm⁻¹")

            if imaginary_freqs:
                imag_str = ", ".join(f"{f:.1f}" for f in imaginary_freqs)
                click.echo(f"  Imaginary frequencies: {imag_str} cm⁻¹")
        except (ValueError, TypeError) as e:
            click.echo(f"  Warning: Could not display frequencies: {e}", err=True)


def _serialize_value(value: Any) -> Any:
    """Recursively convert a value to a strict JSON-serializable type."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        float_val = float(value)
        return float_val if math.isfinite(float_val) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _serialize_value(value.tolist())
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_serialize_value(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return _serialize_value(value.tolist())
        except (AttributeError, ValueError, TypeError):
            pass
    return str(value)


def _serialize_frequency_analysis(
    freq_analysis: Any,
    *,
    frequency_warnings: list[str] | None = None,
    validate: bool = True,
) -> dict[str, Any] | list[Any] | None:
    """Serialize frequency analysis dict or list of dicts to JSON-compatible format."""
    if isinstance(freq_analysis, dict):
        if frequency_warnings is None and validate:
            frequency_warnings = validate_frequency_analysis(freq_analysis)
        if frequency_warnings:
            _echo_frequency_warnings(
                frequency_warnings,
                header="Warning: Frequency analysis validation issues before saving JSON:",
            )
        return {str(k): _serialize_value(v) for k, v in freq_analysis.items()}

    if isinstance(freq_analysis, list):
        serialized_items: list[Any] = []
        for idx, item in enumerate(freq_analysis):
            if item is None:
                serialized_items.append(None)
            elif isinstance(item, dict):
                if frequency_warnings is None and validate:
                    item_warnings = validate_frequency_analysis(item)
                    if item_warnings:
                        _echo_frequency_warnings(
                            item_warnings,
                            header=(
                                f"Warning: Frequency analysis validation issues for image {idx} "
                                "before saving JSON:"
                            ),
                        )
                serialized_items.append({str(k): _serialize_value(v) for k, v in item.items()})
            else:
                serialized_items.append(_serialize_value(item))
        return serialized_items

    click.echo(
        f"Warning: frequency_analysis is not a dict or list (got {type(freq_analysis)}), skipping",
        err=True,
    )
    return None


def save_results_json(
    results: Any,
    output_path: str | Path,
    *,
    frequency_warnings: list[str] | None = None,
    validate_frequency: bool = True,
) -> None:
    """Save complete results dictionary to JSON file atomically."""
    validated_output = validate_output_path(output_path)
    json_path = validate_output_path(f"{os.path.splitext(str(validated_output))[0]}.json")
    if json_path.is_symlink():
        raise PathSecurityError(f"Refusing to overwrite symlink: {json_path}")

    if not isinstance(results, dict):
        msg = f"Results must be a dictionary, got {type(results)}"
        raise ValueError(msg)

    results_dict: dict[str, Any] = results

    serializable_results: dict[str, Any] = {}
    for key, value in results_dict.items():
        if key == "optimized_atoms":
            continue

        if key == "frequency_analysis":
            if value is None:
                serializable_results[key] = None
            else:
                freq_data = _serialize_frequency_analysis(
                    value,
                    frequency_warnings=frequency_warnings,
                    validate=validate_frequency,
                )
                if freq_data is not None:
                    serializable_results[key] = freq_data
        else:
            serializable_results[key] = _serialize_value(value)

    if "frequency_analysis" in results_dict and "frequency_analysis" not in serializable_results:
        click.echo(
            "Warning: frequency_analysis was present in results but could not be serialized",
            err=True,
        )

    try:
        payload = json.dumps(serializable_results, indent=2, allow_nan=False)
    except (TypeError, ValueError) as e:
        msg = f"Failed to serialize results to JSON: {e}"
        raise ValueError(msg) from e

    tmp_path: str | None = None
    try:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=json_path.parent,
            prefix=f".{json_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(payload)
            tmp_file.flush()
        os.replace(tmp_path, json_path)
        tmp_path = None
        click.echo(f"Results saved to: {json_path}")
    except OSError as e:
        msg = f"Failed to write JSON file to {json_path}: {e}"
        raise OSError(msg) from e
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


__all__ = [
    "input_stem",
    "load_atoms_from_xyz",
    "load_path_structures",
    "load_reaction_endpoints",
    "load_structure_or_smiles",
    "parse_kv_pairs",
    "print_frequency_summary",
    "save_results_json",
    "validate_frequency_analysis",
    "write_atoms",
]
