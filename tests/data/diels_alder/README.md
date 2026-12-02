# Diels–Alder fixtures (butadiene + ethene → cyclohexene)

Unmapped reaction SMILES (automatic bond-change mapping + fragment docking):

```text
C=CC=C.C=C>>C1CCC=CC1
```

Equivalent with OpenSMILES atom maps:

```text
[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]>>[CH2:1]1[CH2:6][CH2:5][CH2:4][CH:3]=[CH:2]1
```

Geometries were built with UMA (`uma-s-1p2`) in the `famex-uma` conda env:

- `reactant.xyz` — lightly relaxed butadiene·ethene complex (ethene stacked above the diene)
- `product.xyz` — optimized cyclohexene, atom order aligned to the reactant
- `ts.xyz` — local TS refinement from a reactant/product mix (UMA)

Charge `0`, multiplicity `1` on every file.
