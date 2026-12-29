
import numpy as np

from collective_encoder.testplotters.simple import SimplePlotter


class LatentCorrelationsPlotter(SimplePlotter):
    """
    Test plotter subclass of SimplePlotter that automatically selects all
    latent space dimensions as LD_1, LD_2, ..., LD_D and computes pairwise
    cross-correlations regardless of the latent dimensionality.

    Generates an imshow correlation heatmap and registers summary metrics:
      - `{name}`: 2D numpy array of all pairwise correlations (D x D)
      - `{name}_avg`: Average cross-correlation across off-diagonal elements
      - `{name}_max`: Maximum cross-correlation across off-diagonal elements
      - `{name}_min`: Minimum cross-correlation across off-diagonal elements

    Example YAML configuration:
    ```yaml
    test_plotters:
      - tester_type: LatentCorrelationsPlotter
        tester_args:
          name: "LC"
          correlation_type: "spearman"  # or "pearson"
    ```
    """

    _IDENTIFIER = "LatentCorrelationsPlotter"
    _OPTIONAL_ARGS = SimplePlotter._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        'name': 'LC',
        'correlation_type': 'spearman',
        'use_mu_latent': False,
    })

    def plot(self, data, latent, pred, labels, meta) -> None:
        orig_latents_sel = self.latents_selection
        orig_meta_sel = self.meta_selection
        orig_correlations = self.correlations

        eff_latents_sel = (
            dict(orig_latents_sel)
            if isinstance(orig_latents_sel, dict)
            else orig_latents_sel
        )
        eff_meta_sel = (
            dict(orig_meta_sel)
            if isinstance(orig_meta_sel, dict)
            else orig_meta_sel
        )
        eff_correlations = (
            list(orig_correlations)
            if isinstance(orig_correlations, list)
            else orig_correlations
        )

        # Optionally auto-select posterior mean mu_latent for probabilistic models
        if (
            getattr(self, "use_mu_latent", False)
            and isinstance(meta, dict)
            and "mu_latent" in meta
        ):
            if eff_meta_sel is None:
                arr = np.asarray(meta["mu_latent"])
                n_dims = arr.shape[1] if arr.ndim >= 2 else 1
                eff_meta_sel = {
                    f"LD_{i+1}_mean": ["mu_latent", i] for i in range(n_dims)
                }

        # Automatically select all latent dimensions as LD_1, LD_2, ... if not specified
        if eff_latents_sel is None and eff_meta_sel is None:
            if latent is not None:
                if isinstance(latent, dict):
                    eff_latents_sel = {k: k for k in latent.keys()}
                else:
                    arr = np.asarray(latent)
                    n_dims = arr.shape[1] if arr.ndim >= 2 else 1
                    eff_latents_sel = {f"LD_{i+1}": i for i in range(n_dims)}
            elif isinstance(meta, dict) and "mu_latent" in meta:
                arr = np.asarray(meta["mu_latent"])
                n_dims = arr.shape[1] if arr.ndim >= 2 else 1
                eff_meta_sel = {f"LD_{i+1}": ["mu_latent", i] for i in range(n_dims)}

        # Automatically construct cross-correlation config if not specified
        name = getattr(self, "name", "LC") or "LC"
        corr_type = getattr(self, "correlation_type", "spearman")
        if not eff_correlations:
            if eff_meta_sel is not None and (
                getattr(self, "use_mu_latent", False) or eff_latents_sel is None
            ):
                dim_names = list(eff_meta_sel.keys())
            elif eff_latents_sel is not None:
                dim_names = list(eff_latents_sel.keys())
            elif eff_meta_sel is not None:
                dim_names = list(eff_meta_sel.keys())
            else:
                dim_names = []

            if dim_names:
                dim_str = ":".join(dim_names)
                eff_correlations = [{
                    'name': name,
                    'x': dim_str,
                    'y': dim_str,
                    'type': corr_type,
                }]

        # Run SimplePlotter plotting & correlation pipeline without mutating config state
        try:
            self.latents_selection = eff_latents_sel
            self.meta_selection = eff_meta_sel
            self.correlations = eff_correlations
            super().plot(data=data, latent=latent, pred=pred, labels=labels, meta=meta)
        finally:
            self.latents_selection = orig_latents_sel
            self.meta_selection = orig_meta_sel
            self.correlations = orig_correlations

        # Store 2D array, save data, and log summary results
        matrix_key = f"{name}_matrix"
        corr_matrices = getattr(self, "correlation_matrices", {})
        if matrix_key in corr_matrices:
            matrix_entry = corr_matrices[matrix_key]
            corr_matrix = np.array(matrix_entry["matrix"])
            dim_names = matrix_entry.get("x_labels", [])
            n_dims = corr_matrix.shape[0]

            setattr(self, name, corr_matrix)
            self.LC = corr_matrix
            self.corr_matrix = corr_matrix

            self._save_data(corr_matrix, name)

            lc_avg = self.metrics_dict.get(f"{name}_avg", 0.0)
            lc_max = self.metrics_dict.get(f"{name}_max", 0.0)
            lc_min = self.metrics_dict.get(f"{name}_min", 0.0)

            self.log_result_msg("=" * 60)
            self.log_result_msg(f"Latent Correlations ({name}):")
            self.log_result_msg(f"  Dimensions: {n_dims} ({dim_names})")
            self.log_result_msg(f"  Correlation Type: {corr_type}")
            self.log_result_msg(f"  {name}_avg (Average Cross-Correlation): {lc_avg:.4f}")
            self.log_result_msg(f"  {name}_max (Maximum Cross-Correlation): {lc_max:.4f}")
            self.log_result_msg(f"  {name}_min (Minimum Cross-Correlation): {lc_min:.4f}")
            self.log_result_msg("=" * 60)
