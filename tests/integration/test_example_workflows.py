"""Integration coverage ported from the former example demos.

Runs against UMA with the bundled ACAB geometries. Marked slow; skipped when
UMA is unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase.io import read
from click.testing import CliRunner

import famex
from famex.analysis import ThermodynamicProperties
from famex.analysis.physics_constants import filter_positive_frequencies, ideal_gas_concentration
from famex.analysis.thermodynamics import harmonic_zero_point_energy_ev
from famex.cli import main
from tests.helpers import requires_backend

EXAMPLE_FILES = Path(__file__).resolve().parents[2] / "examples" / "example_files"
REACTANT = EXAMPLE_FILES / "A_C_A_B_A_C_reactant.xyz"
PRODUCT = EXAMPLE_FILES / "A_C_A_B_A_C_product.xyz"
TS = EXAMPLE_FILES / "A_C_A_B_A_C_ts.xyz"
GSM_REACTANT = EXAMPLE_FILES / "zimmermann_002_reactant.xyz"
GSM_PRODUCT = EXAMPLE_FILES / "zimmermann_002_product.xyz"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.integration,
    requires_backend("uma"),
]


def _assert_frequency_json(json_path: Path, *, expect_ts: bool) -> dict[str, Any]:
    assert json_path.exists(), f"missing frequency JSON: {json_path}"
    data = json.loads(json_path.read_text())
    assert "frequency_analysis" in data
    raw_freq = data["frequency_analysis"]
    entries = raw_freq if isinstance(raw_freq, list) else [raw_freq]
    assert len(entries) > 0
    for freq in entries:
        assert isinstance(freq, dict)
        for key in ("frequencies", "zero_point_energy", "thermodynamic_properties"):
            assert key in freq
        frequencies = np.asarray(freq["frequencies"], dtype=float)
        assert frequencies.size > 0
        assert not np.any(np.isnan(frequencies))
        assert not np.all(np.abs(frequencies) < 1e-6)
        assert np.all(np.abs(frequencies) <= 10000)
        zpe = float(freq["zero_point_energy"])
        assert 0.0 < zpe <= 100.0
        thermo = freq["thermodynamic_properties"]
        assert "temperature" in thermo
        assert "entropy_total" in thermo
        if expect_ts:
            assert freq.get("is_ts") is True
            assert "ts_analysis" in freq
            assert freq["ts_analysis"]["n_imaginary_frequencies"] == 1
        else:
            assert freq.get("is_minimum") is True
    return data


def _cli_case(
    target: str,
    strategy: str,
    inputs: list[Path],
    output_name: str,
    *extra: str,
    expect_freq: bool = False,
    expect_ts: bool = False,
) -> tuple[list[str], str, bool, bool]:
    args = [target, "--strategy", strategy, *(str(p) for p in inputs), "--backend", "uma", *extra]
    if expect_freq and "--freq" not in args:
        args.append("--freq")
    args.extend(["--output", output_name])
    return (args, output_name, expect_freq, expect_ts)


@pytest.mark.parametrize(
    ("args", "output_name", "expect_freq", "expect_ts"),
    [
        _cli_case("minima", "local", [REACTANT], "opt.xyz", "--steps", "200", expect_freq=True),
        _cli_case(
            "ts",
            "local",
            [TS],
            "tsopt.xyz",
            "--steps",
            "200",
            "--require-ts",
            expect_freq=True,
            expect_ts=True,
        ),
        _cli_case(
            "minima",
            "interpolate",
            [REACTANT],
            "twoended.xyz",
            "--product",
            str(PRODUCT),
            "--steps",
            "100",
            "--npoints",
            "3",
            "--interp",
            "geodesic",
            expect_freq=True,
        ),
        _cli_case(
            "ts",
            "growing_string",
            [GSM_REACTANT],
            "ts_gsm.xyz",
            "--product",
            str(GSM_PRODUCT),
            "--steps",
            "200",
            "--npoints",
            "11",
            "--step-size",
            "0.1",
            "--distance-threshold",
            "0.5",
            "--require-ts",
            expect_freq=True,
            expect_ts=True,
        ),
        _cli_case(
            "path",
            "interpolate",
            [REACTANT, PRODUCT],
            "interp.xyz",
            "--npoints",
            "5",
            "--interp",
            "geodesic",
        ),
        _cli_case(
            "path",
            "neb",
            [REACTANT, PRODUCT],
            "neb.xyz",
            "--steps",
            "200",
            "--npoints",
            "5",
            "--spring-constant",
            "0.5",
        ),
        _cli_case(
            "path",
            "cineb",
            [REACTANT, PRODUCT],
            "cineb.xyz",
            "--steps",
            "200",
            "--npoints",
            "5",
            "--spring-constant",
            "0.5",
            "--allow-unconverged",
        ),
        _cli_case(
            "path",
            "irc",
            [TS],
            "irc.xyz",
            "--steps",
            "50",
            "--step-size",
            "0.1",
            "--direction",
            "both",
            "--allow-unconverged",
        ),
        _cli_case(
            "ts",
            "local",
            [TS],
            "ts_rfo.xyz",
            "--local-optimizer",
            "rfo",
            "--steps",
            "200",
            expect_freq=True,
            expect_ts=True,
        ),
        _cli_case(
            "minima",
            "local",
            [REACTANT],
            "opt_fd.xyz",
            "--steps",
            "200",
            "--force-finite-diff-hessian",
            expect_freq=True,
        ),
        _cli_case(
            "ts",
            "local",
            [TS],
            "ts_fd.xyz",
            "--steps",
            "100",
            "--force-finite-diff-hessian",
            expect_freq=True,
            expect_ts=True,
        ),
        _cli_case(
            "minima",
            "local",
            [REACTANT],
            "opt_t500.xyz",
            "--steps",
            "200",
            "--temperature",
            "500.0",
            expect_freq=True,
        ),
        _cli_case(
            "ts",
            "local",
            [TS],
            "ts_fix.xyz",
            "--steps",
            "200",
            "--constraints",
            "fix 0",
            expect_freq=True,
            expect_ts=True,
        ),
        _cli_case(
            "minima",
            "local",
            [REACTANT],
            "opt_fix.xyz",
            "--steps",
            "200",
            "--constraints",
            "fix 0",
            expect_freq=True,
        ),
    ],
    ids=[
        "minima_local_freq",
        "ts_local_freq",
        "minima_interpolate_freq",
        "ts_growing_string_freq",
        "path_interpolate",
        "path_neb",
        "path_cineb",
        "path_irc",
        "ts_rfo_freq",
        "minima_fdhess_freq",
        "ts_fdhess_freq",
        "minima_temp500_freq",
        "ts_constrained_freq",
        "minima_constrained_freq",
    ],
)
def test_cli_example_scenarios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    output_name: str,
    expect_freq: bool,
    expect_ts: bool,
) -> None:
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(main, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    out = tmp_path / output_name
    assert out.exists(), f"missing output {out}"
    if output_name == "irc.xyz":
        assert len(read(out, index=":")) > 1
    elif "--npoints" in args:
        expected_n = int(args[args.index("--npoints") + 1])
        frames = read(out, index=":")
        if args[0] == "path":
            assert len(frames) == expected_n
        elif args[0] == "ts":
            assert len(frames) == 1
        else:
            assert 1 <= len(frames) <= expected_n
    if "--constraints" in args:
        ref = read(REACTANT if args[3] == str(REACTANT) else TS)
        np.testing.assert_allclose(read(out).positions[0], ref.positions[0], atol=1e-6)
    if expect_freq:
        data = _assert_frequency_json(out.with_suffix(".json"), expect_ts=expect_ts)
        if "--temperature" in args:
            expected_t = float(args[args.index("--temperature") + 1])
            assert data["frequency_analysis"]["thermodynamic_properties"][
                "temperature"
            ] == pytest.approx(expected_t)


def test_thermochemistry_from_uma_frequencies() -> None:
    atoms = read(REACTANT)
    explorer = famex.Explorer(atoms=atoms, backend="uma", target="minima", strategy="local")
    result = explorer.run(fmax=0.05, steps=200, calculate_frequencies=True)
    optimized = result["optimized_atoms"]
    freq = result["frequency_analysis"]
    props = ThermodynamicProperties(
        freq["frequencies"],
        optimized,
        temperature=298.15,
        method="rrho",
        solvent="none",
    ).calculate_complete_thermodynamics(energy=optimized.get_potential_energy())
    assert np.isfinite(props["gibbs_free_energy"])
    positive = filter_positive_frequencies(np.asarray(freq["frequencies"], dtype=float))
    assert props["zpe"] == pytest.approx(harmonic_zero_point_energy_ev(positive))
    assert props["concentration"] == pytest.approx(ideal_gas_concentration(298.15))
    assert props["gibbs_free_energy"] == pytest.approx(
        props["enthalpy_total"] - 298.15 * props["entropy_total"]
    )
    assert props["free_energy_correction"] == pytest.approx(
        props["gibbs_free_energy"] - optimized.get_potential_energy()
    )
