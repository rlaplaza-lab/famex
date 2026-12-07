# TorchSim batching for band and multi-structure paths

Implementation brief. TorchSim is the batched model runtime. FAMEX keeps every band force law and every sequential step.

## Do not collapse a band

`torch_sim.optimize` minimizes each system independently (FIRE, BFGS, L-BFGS, gradient descent). There is no NEB runner. Passing a CI-NEB or growing-string band to `ts.optimize` drops every image into its own minimum and destroys the path.

Use TorchSim like this:

```text
state = ts.initialize_state(images, device=model.device, dtype=model.dtype)
out = model(state)          # energy [n_systems], forces [n_atoms_total, 3]
# split forces with state.system_idx
# FAMEX applies the NEB / GSM force law and the step
# write new positions back onto the state
```

`ts.optimize(..., optimizer=ts.Optimizer.lbfgs)` is only for structures that do not couple: the images of `minima:interpolate`, the two growing-string endpoints, and the two IRC endpoints.

One local minimum and one local RFO stay on the existing ASE / FAMEX optimizer. A single molecule does not fill the GPU, and the scripted force path is the fast one. TorchSim’s metatomic wrapper differentiates the energy; the PET Hessian path already had to leave the scripted calculator to do that.

## Invariants

- Energies and forces match the serial calculator. Compare in float32 tolerance. The band algorithms are unchanged, so a converged path must match a serial run to that tolerance, not merely reach `fmax`.
- `fmax` stays the maximum absolute Cartesian force component.
- Read `charge` and `spin` from each image’s `atoms.info`. UMA also needs its task head (default `omol`) and, when set, the DFT-D3 forces. A batch that drops these is wrong.
- `create_calculator` caches one calculator and every image holds that same object. `calculate_batch` must return plain lists. It must not leave `self.atoms` / `self.results` so that a later `get_forces` on another image replays the wrong frame.
- `SymmetryCalculatorWrapper` projects forces inside `calculate`. The batch path skips `calculate`, so project each image with `MolecularSymmetry.project_forces` when `should_project` is set.
- Honor ASE constraints already applied to the images. Endpoints of NEB and growing string stay fixed.
- `torch-sim` and `metatomic-torchsim` are optional. Import them inside the backend. If they are missing, `supports_batch_evaluation` stays false and today’s serial path runs. Do not add them to core dependencies.
- Confirm wrapper class names in the installed `torch_sim.models` before wiring them. The names below are the documented ones.

## Backend wrappers

Set `supports_batch_evaluation=True` only when the packed forward exists. `BasePotential.calculate_batch` is still a Python loop; replace that body for these backends. `StrategyUtils.calculate_batch_energies_forces` already falls back to serial calls and must keep doing so.

| Backend | Packed forward | Leave serial |
| --- | --- | --- |
| `pet` | `metatomic_torchsim.MetatomicModel` around the exported UPET model (`upet._models._get_upet_exported_atomistic_model`, the same load as `PETPotential._ensure_hessian_calculator`). `upet` already pulls `metatomic-torchsim`. | |
| `mace` | `torch_sim.models.mace.MaceModel` on the raw MACE module. | |
| `uma` | FairChem wrapper under `torch_sim.models`, with charge, spin, task name, and D3 if `dftd3_functional` is set. Skip the wrapper if it cannot carry those. | |
| `orb` | `torch_sim.models` Orb wrapper. Non-conservative checkpoints must use predicted forces, not autograd. | |
| `aimnet2` | No TorchSim model. `AIMNet2Potential` already runs a module on `{coord, numbers, charge, mult}`. Stack the band into one call when the checkpoint accepts a batch. Re-check `torch_sim.models` first. | |
| `so3lr` | | JAX, not TorchSim. Batch with JAX only if the calculator already vmaps. |
| `tblite`, `pyscf`, `mock` | | CPU / test double. No TorchSim. |

Neighbor lists are per system inside the MetatomicModel (`vesin`, or `nvalchemiops` on CUDA). Memory scales with the sum of the images. `autobatcher=True` is for `ts.optimize` of many independent minima, not for a 11-image band, which fits in one forward.

## Call sites

1. **NEB and CI-NEB.** `NEBOptimizer._calculate_energies_forces` in `famex/strategies/neb_optimizer.py` already calls `StrategyUtils.calculate_batch_energies_forces` on every FIRE iteration, including endpoints. Endpoint energies feed the improved tangent and the climbing-image springs. `famex/strategies/neb.py` and `famex/strategies/ts_cineb.py` need no algorithm change once the calculator’s `calculate_batch` is real. One packed forward per FIRE step.

2. **FIRE step length, same file.** `_FIREBandStepper.step` scales the step when the Euclidean norm of the whole band exceeds `maxstep` (default 0.2 Å). ASE FIRE scales so the largest single-atom displacement is `maxstep`. The band cap makes every atom take a much smaller step and spends the batched forward on extra iterations. Cap per atom. Leave `dt`, `dtmax`, `nmin`, `finc`, `fdec`, `astart`, and `fa` alone.

3. **Growing string band.** `MultiStructureGrowingStringStrategy._evaluate_band` in `famex/strategies/growing_string.py` is a serial loop, called twice per growth iteration. Point it at `calculate_batch_energies_forces`.

4. **Growing string perpendicular steps.** `optimize_perpendicular` runs up to 20 steepest-descent steps per free node, each with its own energy and force call. Nodes do not depend on each other inside one iteration. One packed forward of the free nodes, then the existing per-node accept/reject and step length (`0.01`–`0.1` Å, grow by 1.2, shrink by 0.5). The line search along one node stays sequential. Do not call `ts.optimize`.

5. **Growing string endpoints.** The two `LocalMinimaStrategy` LBFGS calls (200 steps, `fmax` of the run) become one batched LBFGS. The later RFO refine stays single-structure.

6. **TS interpolate.** `PathManager.path_energies` (`famex/io/path_manager.py`) evaluates every image serially so `find_ts_guess` can take the highest. One batch, then the existing single RFO. `famex/strategies/ts_interpolate.py` has no other model calls.

7. **Minima interpolate.** `MultiStructureMinimaInterpolateStrategy.run` in `famex/strategies/minima_interpolate.py` runs a full LBFGS per image. Replace that loop with one batched LBFGS over the path. Keep the result schema: a list of structures, per-image `converged` and `steps_taken`. Run frequency cleanup afterwards, per structure. Match ASE LBFGS only by the final `fmax` and by the final energy being no higher, within the force tolerance. Step traces will differ.

8. **DHS.** `MultiStructureTSDHSStrategy.run` in `famex/strategies/ts_dhs.py` reads both energies at the start of each macro step, then force-minimizes only the moving image. Batch those two evaluations. The distance-constrained loop on the moving image stays sequential.

9. **IRC.** `follow_irc_downhill` in `famex/strategies/irc.py` is a chain. The forward and backward branches do not depend on each other: advance them in one batch of two. Endpoint polishing becomes one batched LBFGS of the two ends. A step inside one branch stays sequential.

10. **Finite-difference Hessians.** `FrequencyAnalysis._calculate_hessian_batch` in `famex/analysis/frequency.py` already wants `calculate_batch` on the displaced geometries. Use it for calculators that finite-difference. Leave analytical Hessians on PET, UMA, MACE, AIMNet2, conservative Orb, SO3LR, and PySCF as they are. A packed FD Hessian is not a substitute for those.

## Tests

- A fake calculator whose `calculate_batch` is one call: NEB issues one batch per FIRE iteration, not one call per image. Growing-string perpendicular relaxation issues one batch per descent iteration.
- Batched and serial energies and forces agree on a tiny PET or MACE system, including a non-zero charge and spin where the backend has them.
- `supports_batch_evaluation is False`, and a batch call that raises, still take the serial path in `StrategyUtils.calculate_batch_energies_forces`.
- Unit tests must not require a GPU.

## Order

PET wrapper and a real `calculate_batch`, then NEB/CI-NEB (the call site exists) and the FIRE per-atom cap. Then the growing-string band and perpendicular loop. Then MACE, UMA, and Orb. Then AIMNet2’s own batched forward. Then `path_energies`, minima interpolate, the DHS pair, and the IRC pair. FD Hessian batch last, and only for calculators that still finite-difference.
