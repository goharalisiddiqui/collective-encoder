# Test Plotters

This module provides tools for plotting, visualizing, and quantitatively evaluating model outputs during the testing phase. Test plotters are attached to a model during evaluation, accumulate batch outputs step-by-step, and generate plots and summary metrics when testing finishes.

## Interface

All test plotters must inherit from `BaseTestPlotter` in `base.py`.

### `BaseTestPlotter`

Inherits from `CEModule`. Subclasses implement:
- `start(self)`: Resets internal batch buffers and metrics before a new test run.
- `add_batch(self, inp, latent, output, labels, meta)`: Buffers batch predictions, latent representations, and ground-truth labels in lists for $O(N)$ concatenation during `finish()`.
- `finish(self)` / `plot(self)`: Concatenates collected batches once and computes metrics/plots written to `self.output_dir`.

Disentanglement metrics (`BaseDisentanglementMetric` subclasses and `DisentanglementPlotter`) collect `["labels", "latent", "meta"]` (avoiding unnecessary input-data buffering for graph models like `BGE`), preserve configuration attributes across repeated `plot()` calls, and support an optional `seed` argument for deterministic RNG reproducibility and lazy subdirectory creation.

## Registration & Resolution

Test plotters are registered under the `"testplotters"` kind in [`__init__.py`](__init__.py) using `collective_encoder.common.registry`:
- **Kind definition**: `define_kind("testplotters", BaseTestPlotter)`
- **Resolution**: `get_module("testplotters", plotter_type)` from `collective_encoder.common.registry` (replacing the legacy `resolver.py`).
- **Adding a new TestPlotter**: Subclass `BaseTestPlotter` and register it in `_BUILTINS` inside `testplotters/__init__.py` or via:
  ```python
  from collective_encoder.common.registry import register
  register("testplotters", "MY_PLOTTER", "my_package.testplotters", "MyPlotter")
  ```

## Available Plotters

| Registry Key | Class | Description |
| :--- | :--- | :--- |
| `SimplePlotter` | `SimplePlotter` | Generic 1D and 2D scatter plots of latent variables and reconstructions vs. ground-truth labels. |
| `LatentCorrelationsPlotter` | `LatentCorrelationsPlotter` | Computes and plots correlation matrices between latent dimensions and physical labels (exposes scalar float summary metrics via `get_metrics()`; supports `use_mu_latent` to evaluate posterior means for probabilistic models). |
| `DisentanglementPlotter` | `DisentanglementPlotter` | Evaluates a suite of formal disentanglement metrics on the learned latent space (supports `use_mu_latent` to evaluate posterior means for probabilistic models). |
| `DisentanglementBetaMetric` | `DisentanglementBetaMetric` | $\beta$-VAE disentanglement score. |
| `DisentanglementFactorMetric` | `DisentanglementFactorMetric` | FactorVAE disentanglement score. |
| `DisentanglementDCIMetric` | `DisentanglementDCIMetric` | DCI (Disentanglement, Completeness, Informativeness) metric. |
| `DisentanglementMIGMetric` | `DisentanglementMIGMetric` | Mutual Information Gap (MIG) metric. |
| `DisentanglementModularityMetric` | `DisentanglementModularityMetric` | Modularity and Explicitness disentanglement score. |
| `DisentanglementSAPMetric` | `DisentanglementSAPMetric` | Separated Attribute Predictability (SAP) score. |
