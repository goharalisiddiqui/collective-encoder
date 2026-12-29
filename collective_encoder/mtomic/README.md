# Mtomic

This module contains utilities to export trained models into the [Metatomic](https://metatomic.org/) ecosystem, enabling deployment of machine learning collective variables back into molecular dynamics engines (like LAMMPS or GROMACS via PLUMED).

## Components

- **`MetatomicCV`** ([`wrapper.py`](wrapper.py)): A PyTorch `nn.Module` wrapper that packages a trained Collective Encoder model together with its Metatomic data processor (such as `MetatomicDistanceDataset`, `MetatomicSOAPDataset`, or `MetatomicSoapPowerSpectrumDataset`) into a single `metatomic.torch`-compatible module for TorchScript export.
  - Infers CV output dimensionality from an explicit `num_outputs` argument, `model.latent_dim`, or `model.num_outputs` (defaulting to `2`).
  - Handles PLUMED's 0-atom dimensionality probe cleanly, returning consistent `"system"` sample labels across both probe and inference calls.
