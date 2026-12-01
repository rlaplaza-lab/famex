"""CLI helper functions for FAMEX."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, TypeGuard

import click
import numpy as np
from ase import Atoms
from ase.io import read as ase_read

from famex.analysis.physics_constants import GAS_CONSTANT, J_PER_MOL_TO_EV
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.core.file_io import write_atoms_safely, write_trajectory_safely
from famex.embed.api import smiles_pair_to_atoms, smiles_to_atoms
from famex.embed.mapping import split_reaction_smiles
from famex.io import pubchem
from famex.io.geometry import read_geometry
from famex.io.pubchem import parse_pubchem_query
from famex.io.xyz_io import read_xyz_with_metadata
from famex.utils.logging import MARK_FAIL, MARK_OK, get_famex_logger

logger = get_famex_logger(__name__)


def parse_kv_pairs(pairs: list[str]) -> dict[str, object]:
    """Parse key=value pairs from CLI with strict numeric typing."""
    result: dict[str, object] = {}
    for item in pairs or []:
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
                    coerced = float(value)
                except ValueError:
                    coerced = value
        result[key] = coerced
    return result


_GEOM_SUFFIXES = {".xyz", ".cif", ".pdb", ".vasp", ".json", ".com", ".gjf", ".mol", ".sdf"}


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


def _is_pubchem_query(text: str) -> bool:
    """Return whether ``text`` is ``pubchem:``, ``cid:``, or a bare numeric CID.

    A bare compound name is not detected. Pass ``pubchem:NAME`` for that.
    """
    stripped = text.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(("pubchem:", "cid:")):
        return True
    if stripped.isdigit():
        try:
            parse_pubchem_query(stripped)
        except ValueError:
            return False
        return True
    return False


def _looks_like_geometry_path(text: str) -> bool:
    path = Path(text)
    return path.suffix.lower() in _GEOM_SUFFIXES or text.startswith(("/", "./", "../"))


def _is_smiles_text(text: str) -> bool:
    """Return whether ``text`` should be parsed as SMILES (not a file or PubChem id)."""
    if _path_is_file(Path(text)) or _looks_like_geometry_path(text):
        return False
    stripped = text.strip()
    return bool(stripped) and not _is_pubchem_query(stripped)


def _embed_smiles_pair(reactant: str, product: str, *, embedder: str) -> tuple[Atoms, Atoms]:
    try:
        return smiles_pair_to_atoms(reactant, product, embedder=embedder)
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise click.BadParameter(str(exc)) from exc


def load_structure_or_smiles(text: str, *, embedder: str = "pysmiles") -> Atoms:
    """Load a geometry file, a PubChem compound, or a SMILES string.

    Paths that look like geometry files and do not exist are reported as
    missing files. ``pubchem:NAME``, ``cid:2244``, and a bare CID download
    from PubChem. Any other missing path is parsed as SMILES.
    ``embedder`` is ``pysmiles`` or ``rdkit``. An existing file is loaded as a
    geometry even if its name looks like a CID.
    """
    path = Path(text)
    try:
        is_existing_file = path.is_file()
    except OSError as exc:
        raise click.BadParameter(f"Cannot read {text!r}: {exc}") from exc
    if is_existing_file:
        return load_atoms_from_xyz(text)

    if _looks_like_geometry_path(text):
        raise click.BadParameter(f"File not found: {text}")

    stripped = text.strip()
    if _is_pubchem_query(stripped):
        try:
            return pubchem.fetch_pubchem(stripped, embedder=embedder)
        except ImportError as exc:
            raise click.ClickException(str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise click.BadParameter(str(exc)) from exc

    if split_reaction_smiles(stripped) is not None:
        raise click.BadParameter(
            f"{text!r} looks like a reaction SMILES (R>>P). Pass it as a single "
            "path endpoint, or provide reactant and product separately."
        )

    try:
        return smiles_to_atoms(text, embedder=embedder)
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise click.BadParameter(
            f"{text!r} is not an existing file or a valid SMILES string ({exc})"
        ) from exc


def load_endpoint_pair(
    reactant: str,
    product: str,
    *,
    embedder: str = "pysmiles",
) -> list[Atoms]:
    """Load reactant/product from files, PubChem, or SMILES with mapping when needed."""
    if _is_smiles_text(reactant) and _is_smiles_text(product):
        return list(_embed_smiles_pair(reactant, product, embedder=embedder))
    return [
        load_structure_or_smiles(reactant, embedder=embedder),
        load_structure_or_smiles(product, embedder=embedder),
    ]


def load_atoms_from_xyz(path: str | Path) -> Atoms:
    """Load atoms from a structure file (XYZ uses FAMEX metadata-aware I/O)."""
    geom = read_geometry(path)
    if isinstance(geom, list):
        geom = geom[-1]
    return geom


def load_path_structures(structures: tuple[str, ...], *, embedder: str = "pysmiles") -> list[Atoms]:
    """Load path endpoints from files, PubChem IDs, or SMILES strings.

    One existing XYZ may be a multi-frame trajectory. A single ``R>>P`` reaction
    SMILES is split and embedded as a mapped pair. Two SMILES inputs are also
    embedded as a pair. Otherwise inputs are loaded one by one, so a reactant
    file can be paired with a product SMILES or ``cid:``.
    """
    if not structures:
        raise ValueError("At least one structure must be provided")

    if len(structures) == 1:
        single = structures[0]
        if _is_smiles_text(single):
            reaction = split_reaction_smiles(single)
            if reaction is not None:
                return list(_embed_smiles_pair(reaction[0], reaction[1], embedder=embedder))
        if single.lower().endswith(".xyz") and _path_is_file(Path(single)):
            try:
                geom_result = read_xyz_with_metadata(single, frame="all")
            except (OSError, ValueError) as exc:
                raise click.BadParameter(
                    f"Failed to read XYZ path structure {single}: {exc}"
                ) from exc
            if isinstance(geom_result, list):
                return list(geom_result)
            return [geom_result]
        return [load_structure_or_smiles(single, embedder=embedder)]

    if len(structures) == 2 and all(_is_smiles_text(text) for text in structures):
        return load_endpoint_pair(structures[0], structures[1], embedder=embedder)

    return [load_structure_or_smiles(text, embedder=embedder) for text in structures]


def _coerce_to_atoms(obj: Any) -> Atoms:
    """Best-effort conversion of various result shapes into an ASE Atoms."""
    if isinstance(obj, Atoms):
        return obj
    if isinstance(obj, dict) and "optimized_atoms" in obj:
        return obj["optimized_atoms"]  # type: ignore[no-any-return]
    if isinstance(obj, list | tuple) and obj and isinstance(obj[0], Atoms):
        return obj[0]
    if isinstance(obj, str) and os.path.exists(obj):
        result = ase_read(obj)
        if isinstance(result, list):
            return result[0]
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
    if not isinstance(frequencies, list | tuple):
        warnings.append(f"Frequencies should be a list/tuple, got {type(frequencies)}")
    elif len(frequencies) == 0:
        warnings.append("Frequencies list is empty")
    else:
        try:
            freq_array = np.array(frequencies)
            if np.any(np.isnan(freq_array)):
                warnings.append("Frequencies contain NaN values")
            if np.all(np.abs(freq_array) < 1e-6):
                warnings.append("All frequencies are near zero (may indicate calculation error)")
        except (ValueError, TypeError):
            warnings.append("Frequencies contain invalid values")

    zpe = frequency_analysis.get("zero_point_energy")
    if zpe is None:
        warnings.append("Zero-point energy is missing")
    elif not isinstance(zpe, int | float):
        warnings.append(f"Zero-point energy should be numeric, got {type(zpe)}")
    elif np.isnan(zpe) or np.isinf(zpe):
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


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not (np.isnan(value) or np.isinf(value))


def _format_thermo_method_label(method: str, freq_cutoff: Any = None) -> str:
    """Human-readable vibrational thermochemistry method label."""
    label = _THERMO_METHOD_LABELS.get(method, method or "RRHO")
    if method in {"grimme", "truhlar"} and _is_finite_number(freq_cutoff):
        return f"{label} (cutoff={float(freq_cutoff):.0f} cm⁻¹)"
    return label


def _format_signed_ev(value: float) -> str:
    return f"{value:+.4f} eV"


def _echo_aligned(label: str, value: str) -> None:
    click.echo(f"    {label:<40}{value}")


def _print_thermochemistry_summary(
    *,
    zpe: Any,
    thermo: dict[str, Any],
    free_energy_correction: float | None,
) -> None:
    """Print correction ladder and optional G−E component breakdown."""
    temperature = float(thermo.get("temperature", 298.15))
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
    click.echo("    ─────────────────────────────────────")
    _echo_aligned("G − E", _format_signed_ev(g_corr))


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
        warnings = validate_frequency_analysis(frequency_analysis)
        if warnings:
            click.echo("Warning: Frequency analysis validation issues:", err=True)
            for warning in warnings:
                click.echo(f"  - {warning}", err=True)

    frequencies = frequency_analysis.get("frequencies", [])
    n_modes = len(frequencies) if isinstance(frequencies, list | tuple) else 0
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

    if frequencies and isinstance(frequencies, list | tuple):
        try:
            real_freqs = [f for f in frequencies if np.real(f) > 0]
            imaginary_freqs = [f for f in frequencies if np.real(f) < 0]

            if real_freqs:
                lowest_real = real_freqs[:3]
                freq_str = ", ".join(f"{np.real(f):.1f}" for f in lowest_real)
                click.echo(f"  Lowest frequencies: {freq_str} cm⁻¹")

            if imaginary_freqs:
                imag_str = ", ".join(f"{np.real(f):.1f}" for f in imaginary_freqs)
                click.echo(f"  Imaginary frequencies: {imag_str} cm⁻¹")
        except (ValueError, TypeError) as e:
            click.echo(f"  Warning: Could not display frequencies: {e}", err=True)


def _serialize_value(value: Any) -> Any:
    """Convert a value to a JSON-serializable type."""
    if isinstance(value, np.ndarray) or hasattr(value, "tolist"):
        try:
            return value.tolist()
        except (AttributeError, ValueError, TypeError):
            pass

    if isinstance(value, np.integer | np.floating):
        return float(value) if isinstance(value, np.floating) else int(value)

    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        pass

    return str(value)


def _serialize_frequency_analysis(freq_analysis: Any) -> dict[str, Any] | None:
    """Serialize frequency analysis dictionary to JSON-compatible format."""
    if not isinstance(freq_analysis, dict):
        click.echo(
            f"Warning: frequency_analysis is not a dict (got {type(freq_analysis)}), skipping",
            err=True,
        )
        return None

    warnings = validate_frequency_analysis(freq_analysis)
    if warnings:
        click.echo(
            "Warning: Frequency analysis validation issues before saving JSON:",
            err=True,
        )
        for warning in warnings:
            click.echo(f"  - {warning}", err=True)

    freq_data: dict[str, Any] = {}
    for k, v in freq_analysis.items():
        serialized = _serialize_value(v)
        if serialized is not None:
            freq_data[k] = serialized

    return freq_data


def save_results_json(results: Any, output_path: str | Path) -> None:
    """Save complete results dictionary to JSON file."""
    json_path = os.path.splitext(str(Path(output_path)))[0] + ".json"

    if not isinstance(results, dict):
        msg = f"Results must be a dictionary, got {type(results)}"
        raise ValueError(msg)

    results_dict: dict[str, Any] = results

    serializable_results: dict[str, Any] = {}
    for key, value in results_dict.items():
        if key == "optimized_atoms":
            continue

        if key == "frequency_analysis" and value:
            freq_data = _serialize_frequency_analysis(value)
            if freq_data is not None:
                serializable_results[key] = freq_data
        else:
            serialized = _serialize_value(value)
            if serialized is not None:
                serializable_results[key] = serialized

    if "frequency_analysis" in results_dict and "frequency_analysis" not in serializable_results:
        click.echo(
            "Warning: frequency_analysis was present in results but could not be serialized",
            err=True,
        )

    try:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(serializable_results, f, indent=2, default=str)
        click.echo(f"Results saved to: {json_path}")
    except OSError as e:
        msg = f"Failed to write JSON file to {json_path}: {e}"
        raise OSError(msg) from e
    except (TypeError, ValueError) as e:
        msg = f"Failed to serialize results to JSON: {e}"
        raise ValueError(msg) from e


__all__ = [
    "input_stem",
    "load_atoms_from_xyz",
    "load_endpoint_pair",
    "load_path_structures",
    "load_structure_or_smiles",
    "parse_kv_pairs",
    "print_frequency_summary",
    "save_results_json",
    "validate_frequency_analysis",
    "write_atoms",
]
