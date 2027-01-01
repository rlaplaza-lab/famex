# Analysis, Thermochemistry & Symmetry

## Frequencies and Hessians

`--freq` (CLI) or `calculate_frequencies=True` (Python) attaches `frequency_analysis` to the result dictionary.

- **Eckart projection**: Full-system Hessians project out translational and rotational modes in mass-weighted Eckart coordinates before diagonalization. Partial-Hessian subspace calculations (`indices=[...]`) skip rigid-body projection (`nfree=0`) so all `3 * len(indices)` localized modes are kept.
- **Stationary-point classification**: Frequencies are in cm⁻¹ (imaginary modes negative). `FrequencyAnalysis.is_minimum()` and `is_transition_state()` partition negative modes into significant imaginary (`< -threshold`, default `-50` cm⁻¹), moderate negative (`[-threshold, -10]` cm⁻¹), and small negative (`(-10, 0)` cm⁻¹).
- **Hessian methods**: `FrequencyAnalysis.calculate_hessian(method=...)` supports `"auto"`, `"direct"`, `"batch"`, `"finite_differences"`, `"energy_finite_differences"`, `"autoselect"`, and `"direct_frequencies"` (returns `None` when a backend provides frequencies without a Hessian; use `require_hessian()` when a matrix is required). Pass `validate_conditioning=False` to skip $O((3N)^3)$ conditioning eigendecompositions during repeated optimizer updates.
- **Symmetry threshold**: `validate_hessian()`, `FrequencyAnalysis`, and `UMAPotential` share `HESSIAN_ASYMMETRY_WARN_THRESHOLD = 1e-5` eV/Å².

## Thermochemistry

```python
from famex.analysis import ThermodynamicProperties

thermo = ThermodynamicProperties(
    freq["frequencies"],
    optimized,
    temperature=298.15,
    pressure=101325.0,   # Pa (1 atm)
    method="rrho",       # rrho | truhlar | grimme
    solvent="none",      # none | H2O | toluene | DMF | AcOH | chloroform
)
props = thermo.calculate_complete_thermodynamics(energy=energy)
```

Imaginary and zero modes are excluded from vibrational sums (with a warning and `n_imaginary_frequencies` recorded in the output). Pass `linear=True`/`False` to `Explorer.calculate_frequencies()` or `ThermodynamicProperties` to override automatic linear-rotor detection. `freq_scale_factor` (default `1.0`) scales harmonic frequencies before ZPE, entropy, and heat capacity.

```{list-table}
:class: fit-table
:header-rows: 1

* - `method`
  - Vibrational treatment
* - `rrho`
  - Standard harmonic oscillator. `zpe` / `zero_point_energy` is the scaled harmonic ZPE; `enthalpy_vib` is the thermal contribution
* - `truhlar`
  - Same energy as `rrho`; modes at or below `freq_cutoff` (default `100` cm⁻¹) are raised to `freq_cutoff` for vibrational entropy
* - `grimme`
  - Low modes are damped toward a free rotor (`freq_cutoff=100` cm⁻¹) for entropy, energy, and `Cv = dU_vib/dT`. `zpe` and `get_thermodynamic_properties()["zero_point_energy"]` are `0.0` (folded into `enthalpy_vib` so reported enthalpy components remain strictly additive; call `FrequencyAnalysis.get_zero_point_energy()` for harmonic ZPE)
```

**Phase & rotational symmetry:**
- Gas phase (`solvent="none"`) uses the ideal-gas concentration at `pressure` (`PV = kT`). Solution phases default to `1.0` mol/L (`pv_term = 0.0`), with opt-in Shakhnovich–Whitesides free-volume scaling (`use_free_volume=True`, default `False`). Setting `concentration` overrides both.
- Rotational symmetry number $\sigma$ is detected via `libmolsymm` using `DEFAULT_THERMO_SYMMETRY_TOLERANCE = 0.05` Å (absorbing typical `1e-3`–`5e-3` Å optimization noise) unless `symmetry_number` or `point_group` is passed explicitly. Tighten `--symmetry-tolerance` / `symmetry_tolerance` if distinguishing conformers with smaller asymmetry.
- Quasi-linear geometries smoothly transition between linear and non-linear rotors via an exact 1D axial quantum rotor sum.

See `examples/thermochemistry.py` for a full runnable example.

## Point-Group Symmetrization

By default, FAMEX uses [libmolsymm](https://github.com/rlaplaza-lab/libmolsymm/) (`>=3.3.0`) to detect the molecular point group and project forces and Hessians without altering input coordinates:

- Disable with `--no-symmetry` / `Explorer(..., symmetry=False)`.
- Enforce a point group with `--point-group C2v` / `point_group="C2v"`: coordinates are projected onto the group within `--symmetry-tolerance` (default `1e-3` Å for PES symmetrization) or raise an error if incompatible.
- Active symmetry automatically uses `libmolsymm` `DisplacementSet` to reduce displaced force evaluations during finite-difference Hessians.
- Multi-endpoint path strategies (`neb`, `cineb`, `growing_string`, `dhs`, `interpolate`) keep symmetry active only when endpoints share the same point group and principal axis; single-structure `irc` keeps symmetry active.

## Path Interpolation Methods

```{list-table}
:class: fit-table
:header-rows: 1

* - Method
  - Description
  - Best for
* - `geodesic`
  - Distance-preserving geodesic interpolation (default for `minima:interpolate`, `path`)
  - General reaction paths
* - `idpp`
  - Image-Dependent Pair Potential (default for `ts:interpolate`, `ts:cineb`)
  - Large geometric rearrangements
* - `linear`
  - Straight-line Cartesian interpolation
  - Quick initial guesses
```
