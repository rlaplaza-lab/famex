#!/usr/bin/env python3
"""Single-point BH28 barriers on the published reference geometries.

The reoptimization benchmark starts from these geometries and relaxes them.
This script evaluates the barrier on the geometries as published, with no
optimization, using the same reactant partitioning and the same reference
barriers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ase import Atoms
from ase.io import read

from famex import create_calculator
from famex.core.file_io import atomic_write_json
from famex.utils.device import resolve_backend_device

DATASET_DIR = Path(__file__).resolve().parent / "bh28_dataset"

BIMOLECULAR_REACTANTS: dict[str, list[str]] = {
    "CADBH_1": ["CADBH_1_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_2": ["CADBH_2_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_3": ["CADBH_3_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_4": ["CADBH_4_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_5": ["CADBH_5_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_6": ["CADBH_6_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_7": ["CADBH_7_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_8": ["CADBH_8_min.xyz", "CADBH_c2h4.xyz"],
    "CADBH_9": ["CADBH_9_min.xyz", "CADBH_c2h4.xyz"],
    "BHPERI_6": ["BHPERI_6_min.xyz", "CADBH_c2h4.xyz"],
}


def _split_backend_spec(spec: str, fallback_model: str | None = None) -> tuple[str, str | None]:
    backend, _, model = spec.strip().partition(":")
    return backend.strip(), model.strip() or fallback_model


def _load_atoms(path: Path) -> Atoms:
    atoms = read(str(path))
    return atoms[0] if isinstance(atoms, list) else atoms


def _energy(atoms: Atoms, calculator) -> float:
    image = atoms.copy()
    image.calc = calculator
    return float(image.get_potential_energy())


def static_barriers(backend: str, model_name: str | None, device: str | None) -> dict:
    base_backend, resolved_model = _split_backend_spec(backend, model_name)
    resolved_device = resolve_backend_device(base_backend, device)
    reference_barriers = json.loads((DATASET_DIR / "reference_barrier_heights.json").read_text())
    calculator = create_calculator(base_backend, model_name=resolved_model, device=resolved_device)
    reactions = {}
    for name, reference in reference_barriers.items():
        reactant_files = BIMOLECULAR_REACTANTS.get(name, [f"{name}_min.xyz"])
        reactants = [_load_atoms(DATASET_DIR / filename) for filename in reactant_files]
        ts = _load_atoms(DATASET_DIR / f"{name}_ts.xyz")
        reactant_energy = sum(_energy(reactant, calculator) for reactant in reactants)
        ts_energy = _energy(ts, calculator)
        barrier = ts_energy - reactant_energy
        reactions[name] = {
            "reference_barrier": reference,
            "reactant_energy": reactant_energy,
            "ts_energy": ts_energy,
            "barrier_height": barrier,
            "absolute_error": barrier - reference,
            "n_reactants": len(reactants),
        }
    return {
        "backend": base_backend,
        "model_name": resolved_model,
        "device": resolved_device,
        "reactions": reactions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = static_barriers(args.backend, args.model, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, payload)
    errors = [row["absolute_error"] for row in payload["reactions"].values()]
    print(
        f"{args.backend} {args.model or 'default'}: "
        f"{len(errors)} static barriers written to {output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
