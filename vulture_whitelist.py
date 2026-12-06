"""Vulture allowlist for intentional public API, ASE hooks, and dynamic use.

Run: ``vulture famex/ vulture_whitelist.py --exclude famex/example_utils``
"""

# Lazy package attribute loaders
_.__getattr__  # noqa: F821

# HessianComparisonReport user-facing helpers (covered by unit tests)
HessianComparisonReport.print_summary  # noqa: F821
HessianComparisonReport.compare_frequencies  # noqa: F821

# Click subcommand (registered via decorator)
verify  # noqa: F821

# ASE constraint protocol hooks
HarmonicRestraintConstraint.adjust_potential_energy  # noqa: F821
HarmonicRestraintConstraint.adjust_forces  # noqa: F821
HarmonicRestraintConstraint.todict  # noqa: F821

# Public charge/spin helper (covered by unit tests)
check_missing_charge_spin  # noqa: F821

# Explorer constructors / I/O helpers
Explorer.from_file  # noqa: F821
Explorer.from_reaction  # noqa: F821
Explorer.load_structure  # noqa: F821
Explorer.save_structure  # noqa: F821
Explorer.save_trajectory  # noqa: F821
Explorer.save_vibrational_modes  # noqa: F821

# RDKit EmbedParameters attributes written for side effects
_.randomSeed  # noqa: F821
_.numThreads  # noqa: F821
_.enableSequentialRandomSeeds  # noqa: F821

# AIMNet2 public helper (covered by unit tests)
is_aimnet_package_model  # noqa: F821

# Backend potential classes (loaded dynamically by registry)
OrbPotential  # noqa: F821
PySCFPotential  # noqa: F821
TBLitePotential  # noqa: F821

# Context-manager attribute written for side effects
_.disable  # noqa: F821

# Logging helper (covered by unit/integration tests)
get_famex_log_level  # noqa: F821

# Exception attribute for callers/tests
BackendError.available_backends  # noqa: F821

# Device helper used by examples and unit tests
print_device_info  # noqa: F821
