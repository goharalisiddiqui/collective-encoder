# Data Labelers

This module provides tools for computing target "labels" or auxiliary physical properties for molecular structures and trajectories. These labels can be used for supervised learning, latent space evaluation, or physics-informed loss calculations (e.g., Structure Factors, Steinhardt order parameters, Dihedrals, Coordination numbers).

## Interface

All data labelers must inherit from `BaseLabeler` defined in `base.py`.

### `BaseLabeler`

`BaseLabeler` inherits from `CEModule` and defines the core label computation contract:
- `get_label_names(self) -> List[str]`: Returns the list of dictionary keys / label names produced by the labeler.
- `compute(self, indices: Optional[List[int]] = None) -> Dict[str, np.ndarray]`: Computes a dictionary mapping label keys to NumPy arrays either for the current frame (MDAnalysis-based labelers) or for a batch of row/frame indices (tabular/external labelers).
- `reinitialize(self, **args) -> None`: Optional hook to reset state when the underlying trajectory/DataFrame changes (e.g., across multiprocessing workers).

Depending on the data source, concrete labelers inherit from:
- `MDALabeler` (`mda.py`): Per-frame computation on a positioned MDAnalysis `Universe`, with worker-safe `reinitialize(universe=...)` and PBC box validation (`_get_valid_pbc_box`).
- `BaseLabeler` (`base.py`): Direct subclassing for tabular (`ColumnSelectorLabeler`), external array (`FromExternalLabeler`), pass-through (`DummyLabeler`), or composite (`ConcatLabeler`) labelers.

## Registration & Resolution

Data labelers are registered under the `"datalabelers"` kind in [`__init__.py`](__init__.py) using `collective_encoder.common.registry`:
- **Kind definition**: `define_kind("datalabelers", BaseLabeler)`
- **Resolution**: `get_module("datalabelers", labeler_type)` from `collective_encoder.common.registry` (replacing the legacy `resolver.py`).
- **Adding a new labeler**: Subclass `BaseLabeler` (or `MDALabeler`) and register it in `_BUILTINS` inside `datalabelers/__init__.py` or via:
  ```python
  from collective_encoder.common.registry import register
  register("datalabelers", "MY_LABELER", "my_package.labelers", "MyLabeler")
  ```

## Available Labelers

| Registry Key | Class | Description |
| :--- | :--- | :--- |
| `DUMMY` | `DummyLabeler` | No-op pass-through labeler returning zeros for unsupervised pipelines. |
| `COORDINATION` | `CoordinationCountLabeler` | Computes smooth atomic coordination numbers. |
| `DISTANCE` | `DistanceValueLabeler` | Computes minimum-image (validated PBC-aware) pairwise distances between specified atom pairs. |
| `DIHEDRAL` | `DihedralValueLabeler` | Computes validated PBC-aware dihedral angles for quadruplets of atoms. |
| `TOPOLOGY` | `TopologyLabeler` | Extracts bond lengths, bond angles, and continuous $(\cos, \sin)$ torsion angles from molecular graph topology. |
| `COLUMN_SELECTOR` | `ColumnSelectorLabeler` | Extracts specified named columns from a tabular `pandas.DataFrame` (e.g., PLUMED output). |
| `STRUCTURE_FACTOR` (or `STATIC_STRUCTURE_FACTOR`) | `StaticStructureFactorLabeler` | Computes static structure factors $S(q)$ using warning-free `np.sinc(q r / \pi)` evaluation (including $q=0$). |
| `DEBYE_STRUCTURE_FACTOR` | `DebyeStructureFactorLabeler` | Computes isotropic Debye scattering structure factors using warning-free `np.sinc(q r / \pi)` evaluation (including $q=0$). |
| `STEINHARDT` (or `STEINHARDT_ORDER_PARAMETER`) | `SteinhardtOrderParameterLabeler` | Computes Steinhardt bond-orientational order parameters ($q_l$, $Q_l$). |
| `CONCAT` | `ConcatLabeler` | Concatenates the outputs of multiple labelers into a single label array. |
| `FROM_EXTERNAL` | `FromExternalLabeler` | Extracts pre-computed label arrays from external dataset mappings (e.g., `.npz` or Hugging Face datasets). |
