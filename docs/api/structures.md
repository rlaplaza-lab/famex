# Structures, Embedding, Docking & I/O

## Geometry & XYZ I/O

```{eval-rst}
.. automodule:: famex.io.geometry
   :members:

.. automodule:: famex.io.xyz_io
   :members: read_xyz_with_metadata, write_xyz_with_metadata, validate_xyz_structure
```

## SMILES Embedding, Conformers & Docking

```{eval-rst}
.. automodule:: famex.embed.api
   :members: smiles_to_atoms, smiles_pair_to_atoms, embed_smiles

.. automodule:: famex.embed.mlip_embed
   :members: MLIPEmbedConfig, embed_with_mlip

.. automodule:: famex.embed.conformers
   :members: ConformerConfig, ConformerEnsemble, generate_conformers

.. automodule:: famex.dock.rigid_dock
   :members: RigidDockConfig, DockResult, dock_complex_mlip, dock_reaction_mlip, dock_reaction_endpoints_mlip
```

## PubChem

```{eval-rst}
.. automodule:: famex.io.pubchem
   :members: fetch_pubchem, parse_pubchem_query
```

## Reaction Paths & Multi-Fragment Assembly

```{eval-rst}
.. automodule:: famex.io.path_manager
   :members:

.. automodule:: famex.io.reaction
   :members: load_atoms_from_path, load_structure_or_smiles, load_complex, load_reaction_endpoints, concatenate_fragments, split_reaction_smiles

.. automodule:: famex.io.reaction_align
   :members: align_endpoints
```

## Vibrational Mode Animations

```{eval-rst}
.. automodule:: famex.io.modes
   :members: PreparedVibrationalModes, prepare_vibrational_modes, write_vibrational_modes, modes_output_dir
```
