from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from collective_encoder.testplotters.disentanglement_metrics.base import (
    BaseDisentanglementMetric,
)


class MajorityVoteClassifier:
    r"""
    Majority-vote classifier for discrete input features (e.g. latent dimension index).
    Maps each latent dimension d* \in {0, ..., D-1} to the most frequent ground-truth factor k.
    As proven in Kim & Mnih (ICML 2018), this is the optimal, deterministic, parameter-free
    classifier when both inputs and targets are discrete.
    """
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize the deterministic majority-vote classifier.

        Parameters
        ----------
        random_state : int, optional
            Optional random seed accepted for scikit-learn API compatibility
            (unused because majority voting is deterministic). Default is ``None``.
        """
        self.random_state = random_state
        self.vote_map_: Dict[int, int] = {}
        self.majority_class_: int = 0
        self.classes_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MajorityVoteClassifier":
        """
        Fit the majority-vote mapping from discrete input features to factor classes.

        Parameters
        ----------
        X : numpy.ndarray
            Discrete integer input features (e.g., argmin latent dimension indices)
            of shape ``(N,)`` or ``(N, 1)``.
        y : numpy.ndarray
            Integer ground-truth factor class labels of shape ``(N,)`` or ``(N, 1)``.

        Returns
        -------
        MajorityVoteClassifier
            The fitted classifier instance (``self``).
        """
        X_flat = np.squeeze(np.asarray(X, dtype=int))
        y_flat = np.squeeze(np.asarray(y, dtype=int))
        self.classes_ = np.unique(y_flat)

        if len(y_flat) == 0:
            return self

        # Overall fallback majority class
        u_classes, counts = np.unique(y_flat, return_counts=True)
        self.majority_class_ = int(u_classes[np.argmax(counts)])

        # Majority vote per discrete feature / dimension
        self.vote_map_ = {}
        for d in np.unique(X_flat):
            mask = (X_flat == d)
            y_d = y_flat[mask]
            c_vals, c_counts = np.unique(y_d, return_counts=True)
            self.vote_map_[int(d)] = int(c_vals[np.argmax(c_counts)])

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict factor class labels for discrete input features.

        Unseen feature values fall back to the overall training majority class.

        Parameters
        ----------
        X : numpy.ndarray
            Discrete integer input features of shape ``(N,)``, ``(N, 1)``, or
            a 0-D scalar array.

        Returns
        -------
        numpy.ndarray
            1-D integer array of predicted factor class indices.
        """
        X_flat = np.squeeze(np.asarray(X, dtype=int))
        if X_flat.ndim == 0:
            return np.array([self.vote_map_.get(int(X_flat), self.majority_class_)])
        return np.array([self.vote_map_.get(int(d), self.majority_class_) for d in X_flat], dtype=int)


class DisentanglementFactorMetric(BaseDisentanglementMetric):
    """
    This implements the FactorVAE test metric for disentangled representations.
    Theoretical basis: Kim and Mnih et al. (ICML 2018):
    "Disentangling by Factorising"
    https://proceedings.mlr.press/v80/kim18b/kim18b.pdf

    Key Algorithm:
    1. Globally normalize all latent dimensions by their empirical standard deviation:
       z_hat_d = z_d / std(z_d)
    2. For each factor k, generate batches of size L where factor k is held constant
       while other factors vary.
    3. Compute empirical variance V_d for each normalized latent dimension in the batch.
    4. The feature is the dimension with minimum variance: d* = argmin_d V_d.
       The target class is the index of the fixed generative factor k.
    5. Evaluate classification accuracy using a Majority-Vote Classifier across held-out splits.
    """
    _IDENTIFIER = "DisentanglementFactorMetric"
    _OPTIONAL_ARGS = BaseDisentanglementMetric._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        'batch_size_L': 50,                 # Number of samples per batch to compute empirical variance (L >= 2)
        'max_batches_per_factor': 1000,     # Maximum variance batches generated per factor category
    })

    def _log_and_save_results(self, results: Dict[str, Any], factor_names: List[str]) -> None:
        super()._log_and_save_results(results, factor_names)
        t_mean = results["test_accuracy_stats"]["mean"]
        tr_mean = results["train_accuracy_stats"]["mean"]
        self.set_metric("factor_score", t_mean)
        self.set_metric("factor_vae_score", t_mean)
        self.set_metric("factor_train_acc", tr_mean)

    def _run_evaluation(
        self,
        factor_dict: Dict[str, np.ndarray],
        latent_array: np.ndarray,
        factor_names: List[str],
        latent_dim_names: List[str],
    ) -> None:
        """
        Evaluate FactorVAE score using sample-disjoint train/test splits.

        Splits raw samples into disjoint train and test subsets before fitting
        ``global_std`` on training samples only and constructing variance
        batches independently in each split. Falls back to batch-level
        splitting only when a very small dataset cannot yield >= 2 classes in
        disjoint sample splits.
        """
        num_samples = latent_array.shape[0]
        num_models = max(1, int(getattr(self, "num_models", 10)))
        conf_level = float(getattr(self, "confidence_interval", 0.95))
        test_split_ratio = float(getattr(self, "test_split", 0.3))

        rng = self._get_rng()
        seeds = rng.integers(0, 2**31 - 1, size=num_models)
        sample_indices = np.arange(num_samples)

        all_test_acc: List[float] = []
        all_train_acc: List[float] = []
        all_cm: List[np.ndarray] = []
        factor_test_accs: Dict[str, List[float]] = {fname: [] for fname in factor_names}
        train_sizes: List[int] = []
        test_sizes: List[int] = []
        last_counts: Dict[str, int] = {fname: 0 for fname in factor_names}
        last_diag: Any = None
        last_train_X: Optional[np.ndarray] = None
        last_train_y: Optional[np.ndarray] = None
        last_train_factors: Optional[Dict[str, np.ndarray]] = None
        last_train_latents: Optional[np.ndarray] = None
        all_classes_list = list(range(len(factor_names)))
        evaluated_class_set = set()

        for seed_val in seeds:
            tr_idx, te_idx = train_test_split(
                sample_indices,
                test_size=test_split_ratio,
                random_state=int(seed_val),
            )
            f_tr = {k: v[tr_idx] for k, v in factor_dict.items()}
            f_te = {k: v[te_idx] for k, v in factor_dict.items()}
            z_tr = latent_array[tr_idx]
            z_te = latent_array[te_idx]

            split_rng_tr = np.random.default_rng(int(seed_val))
            split_rng_te = np.random.default_rng(int(seed_val) + 1)
            X_train, y_train, tr_counts, tr_diag = self._construct_dataset(
                factor_dict=f_tr, latent_array=z_tr, rng=split_rng_tr
            )
            X_test, y_test, te_counts, _ = self._construct_dataset(
                factor_dict=f_te,
                latent_array=z_te,
                rng=split_rng_te,
                global_std=tr_diag.get("global_std"),
                active_mask=tr_diag.get("active_mask"),
            )

            if (
                X_train.shape[0] == 0
                or X_test.shape[0] == 0
                or len(np.unique(y_train)) < 2
                or len(np.unique(y_test)) < 2
            ):
                continue

            clf = self._get_classifier(seed=int(seed_val))
            clf.fit(X_train, y_train)
            y_train_pred = clf.predict(X_train)
            y_test_pred = clf.predict(X_test)

            all_train_acc.append(float(accuracy_score(y_train, y_train_pred)))
            all_test_acc.append(float(accuracy_score(y_test, y_test_pred)))
            train_sizes.append(int(X_train.shape[0]))
            test_sizes.append(int(X_test.shape[0]))

            present_classes = np.unique(np.concatenate([y_train, y_test]))
            evaluated_class_set.update(int(c) for c in present_classes)
            for c in all_classes_list:
                mask = y_test == c
                if np.sum(mask) > 0:
                    factor_test_accs[factor_names[c]].append(
                        float(accuracy_score(y_test[mask], y_test_pred[mask]))
                    )
            all_cm.append(
                confusion_matrix(y_test, y_test_pred, labels=all_classes_list)
            )
            last_counts = {
                fname: tr_counts.get(fname, 0) + te_counts.get(fname, 0)
                for fname in factor_names
            }
            last_diag = tr_diag
            last_train_X = X_train
            last_train_y = y_train
            last_train_factors = f_tr
            last_train_latents = z_tr

        if not all_test_acc:
            self.log_warn(
                "Sample-disjoint train/test split yielded insufficient batches; "
                "falling back to batch-level evaluation."
            )
            super()._run_evaluation(
                factor_dict=factor_dict,
                latent_array=latent_array,
                factor_names=factor_names,
                latent_dim_names=latent_dim_names,
            )
            return

        if (
            getattr(self, "plot_training_points", False)
            and last_train_X is not None
            and last_train_y is not None
            and last_train_factors is not None
            and last_train_latents is not None
        ):
            self._plot_and_save_training_points(
                factor_dict=last_train_factors,
                latent_array=last_train_latents,
                diagnostic_info=last_diag,
                X=last_train_X,
                y=last_train_y,
                factor_names=factor_names,
                latent_dim_names=latent_dim_names,
            )

        evaluated_classes = sorted(evaluated_class_set)
        evaluated_factors = [factor_names[c] for c in evaluated_classes]
        cm_stack = np.asarray(all_cm, dtype=float)
        cm_sub = cm_stack[:, evaluated_classes, :][:, :, evaluated_classes]
        cm_mean = np.mean(cm_sub, axis=0)
        cm_std = (
            np.std(cm_sub, axis=0, ddof=1)
            if len(all_test_acc) > 1
            else np.zeros_like(cm_mean)
        )

        test_stats = self._compute_ci(all_test_acc, confidence_level=conf_level)
        train_stats = self._compute_ci(all_train_acc, confidence_level=conf_level)
        per_factor_stats = {
            fname: (
                self._compute_ci(factor_test_accs[fname], confidence_level=conf_level)
                if factor_test_accs[fname]
                else None
            )
            for fname in evaluated_factors
        }

        results = {
            "num_models": len(all_test_acc),
            "confidence_level": conf_level,
            "test_accuracy_stats": test_stats,
            "train_accuracy_stats": train_stats,
            "all_test_accuracies": np.array(all_test_acc),
            "all_train_accuracies": np.array(all_train_acc),
            "per_factor_stats": per_factor_stats,
            "confusion_matrix_mean": cm_mean,
            "confusion_matrix_std": cm_std,
            "evaluated_factors": evaluated_factors,
            "factor_sample_counts": last_counts,
            "total_samples": int(train_sizes[0] + test_sizes[0]),
            "train_samples": int(train_sizes[0]),
            "test_samples": int(test_sizes[0]),
        }

        self._log_and_save_results(results, factor_names)
        if self.plot_confusion_matrix and results.get("confusion_matrix_mean") is not None:
            self._plot_and_save_confusion_matrix(
                cm_mean=results["confusion_matrix_mean"],
                factor_names=results["evaluated_factors"],
                accuracy_stats=results["test_accuracy_stats"],
                num_models=results["num_models"],
            )

    def _construct_dataset(
        self,
        factor_dict: Dict[str, np.ndarray],
        latent_array: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        global_std: Optional[np.ndarray] = None,
        active_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], Dict[str, Any]]:
        """
        1. Normalizes latent dimensions by empirical standard deviation.
        2. Gathers batches of size L for each fixed factor and calculates per-dimension variance.
        3. Identifies d* = argmin_d Var(z_hat_d) as feature X, and factor index k as label y.
        """
        if rng is None:
            rng = self._get_rng()
        factor_names = list(factor_dict.keys())
        num_samples, num_latents = latent_array.shape

        # Step 1: Global representation normalization by empirical standard deviation
        if global_std is None:
            global_std = np.std(latent_array, axis=0, ddof=1 if num_samples > 1 else 0)
        if active_mask is None:
            active_mask = global_std > 1e-12
        if not np.any(active_mask):
            self.log_warn(
                "All latent dimensions have zero variance (std <= 1e-12); "
                "cannot compute FactorVAE metric."
            )
            return (
                np.empty((0, 1), dtype=int),
                np.empty(0, dtype=int),
                {},
                {"global_std": global_std, "active_mask": active_mask},
            )
        global_std_safe = np.where(active_mask, global_std, 1.0)
        norm_latents = latent_array / global_std_safe

        factor_matrix = np.column_stack([factor_dict[k] for k in factor_names])
        num_factors = len(factor_names)

        l_batch = max(2, int(getattr(self, "batch_size_L", 50)))
        max_batches = int(getattr(self, "max_batches_per_factor", 1000))

        all_argmin_dims = []
        all_y = []
        factor_sample_counts = {}
        diagnostic_info = {
            "factor_batches": {},
            "variance_profiles": {},
            "norm_latents": norm_latents,
            "global_std": global_std_safe,
            "active_mask": active_mask,
        }

        for k_idx, factor_name in enumerate(factor_names):
            tol_k = self._get_factor_tolerance(factor_name)
            var_thresh_k = self._get_variation_threshold(factor_name)

            target_vals = factor_matrix[:, k_idx]
            other_indices = [idx for idx in range(num_factors) if idx != k_idx]
            other_vals = factor_matrix[:, other_indices]

            # Sort samples by target factor for fast binary range search
            sort_order = np.argsort(target_vals)
            sorted_targets = target_vals[sort_order]
            sorted_others = other_vals[sort_order]
            sorted_latents = norm_latents[sort_order]

            batches_indices = []
            batches_variances = []
            argmin_dims = []

            # Randomize anchor search order to sample diverse factor values
            anchor_indices = rng.permutation(num_samples)

            for i in anchor_indices:
                val_i = sorted_targets[i]
                left = np.searchsorted(sorted_targets, val_i - tol_k, side='left')
                right = np.searchsorted(sorted_targets, val_i + tol_k, side='right')

                if right - left < 2:
                    continue

                candidates = np.arange(left, right)
                diff_others = np.abs(sorted_others[candidates] - sorted_others[i])
                max_diff = np.max(diff_others, axis=-1)
                valid = candidates[max_diff >= var_thresh_k]

                # We need valid points that vary in other factors plus anchor point
                valid_set = np.unique(np.append(valid, i))
                if len(valid_set) < 2:
                    continue

                # Sample batch of size L (or all valid points if fewer than L)
                if len(valid_set) >= l_batch:
                    batch_idx = rng.choice(valid_set, size=l_batch, replace=False)
                else:
                    batch_idx = valid_set

                # Compute empirical variance across batch for each normalized latent dimension
                batch_latents = sorted_latents[batch_idx]
                batch_var = np.var(batch_latents, axis=0, ddof=1 if len(batch_idx) > 1 else 0)

                # Feature: index of active dimension with lowest variance
                # (exclude constant/pruned dimensions with global std <= 1e-12)
                masked_var = np.where(active_mask, batch_var, np.inf)
                min_dim = int(np.argmin(masked_var))

                batches_indices.append(sort_order[batch_idx])
                batches_variances.append(batch_var)
                argmin_dims.append(min_dim)

                if len(argmin_dims) >= max_batches:
                    break

            count = len(argmin_dims)
            factor_sample_counts[factor_name] = count

            if count == 0:
                self.log_warn(
                    f"Category '{factor_name}' has 0 valid variance batches "
                    f"(tolerance={tol_k}, variation_threshold={var_thresh_k}, batch_size_L={l_batch}). Skipping category."
                )
                continue

            if count < self.min_samples_warning:
                self.log_warn(
                    f"Category '{factor_name}' has only {count} variance batches "
                    f"(< {self.min_samples_warning}). "
                    f"The test data may be too small for the metric to be robust."
                )

            all_argmin_dims.extend(argmin_dims)
            all_y.extend([k_idx] * count)

            diagnostic_info["factor_batches"][factor_name] = batches_indices
            diagnostic_info["variance_profiles"][factor_name] = np.array(batches_variances)

        if len(all_argmin_dims) == 0:
            return np.empty((0, 1), dtype=int), np.empty(0, dtype=int), factor_sample_counts, diagnostic_info

        X = np.array(all_argmin_dims, dtype=int)[:, np.newaxis]
        y = np.array(all_y, dtype=int)

        return X, y, factor_sample_counts, diagnostic_info

    def _get_classifier(self, seed: Optional[int] = None) -> MajorityVoteClassifier:
        """Instantiates the optimal, deterministic Majority-Vote Classifier."""
        return MajorityVoteClassifier(random_state=seed)

    def _plot_and_save_training_points(
        self,
        factor_dict: Dict[str, np.ndarray],
        latent_array: np.ndarray,
        diagnostic_info: Any,
        X: np.ndarray,
        y: np.ndarray,
        factor_names: List[str],
        latent_dim_names: Optional[List[str]] = None,
    ) -> None:
        """
        Plots the FactorVAE metric training data:
        1. In the generative factor space showing batch clusters for each factor.
        2. Normalized latent variance profiles showing which latent dimension exhibits minimum variance.
        """
        if not isinstance(diagnostic_info, dict):
            return

        factor_batches = diagnostic_info.get("factor_batches", {})
        variance_profiles = diagnostic_info.get("variance_profiles", {})

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(factor_names))))

        # Left panel: Generative factor space clusters
        f_x_name = factor_names[0]
        f_y_name = factor_names[1] if len(factor_names) > 1 else factor_names[0]
        f_x = factor_dict[f_x_name]
        f_y = factor_dict[f_y_name]

        rng = self._get_rng()
        bg_subsample = min(5000, len(f_x))
        bg_idx = rng.choice(len(f_x), size=bg_subsample, replace=False)
        ax1.scatter(f_x[bg_idx], f_y[bg_idx], c='lightgray', s=8, alpha=0.3, label='Dataset Samples')

        for k_idx, fname in enumerate(factor_names):
            batches = factor_batches.get(fname, [])
            if len(batches) == 0:
                continue

            num_disp_batches = min(50, len(batches))
            disp_batch_idx = rng.choice(len(batches), size=num_disp_batches, replace=False)
            sampled_pts = np.unique(np.concatenate([batches[b] for b in disp_batch_idx]))

            color = colors[k_idx % len(colors)]
            ax1.scatter(f_x[sampled_pts], f_y[sampled_pts], color=color, s=16, alpha=0.7, label=f"Fixed '{fname}' batches")

        ax1.set_xlabel(f"Generative Factor: {f_x_name}", fontsize=10)
        ax1.set_ylabel(f"Generative Factor: {f_y_name}", fontsize=10)
        ax1.set_title("Constant Factor Batches in Generative Space", fontsize=11)
        ax1.legend(loc='best', fontsize=8)

        # Right panel: Mean normalized variance per latent dimension
        num_latents = latent_array.shape[1]
        ld_labels = latent_dim_names if latent_dim_names else [f"LD_{i+1}" for i in range(num_latents)]
        x_positions = np.arange(num_latents)
        bar_width = 0.8 / max(1, len(factor_names))

        for k_idx, fname in enumerate(factor_names):
            v_prof = variance_profiles.get(fname)
            if v_prof is None or len(v_prof) == 0:
                continue

            mean_var = np.mean(v_prof, axis=0)
            color = colors[k_idx % len(colors)]
            ax2.bar(
                x_positions + (k_idx - len(factor_names) / 2.0 + 0.5) * bar_width,
                mean_var,
                width=bar_width,
                color=color,
                alpha=0.8,
                label=f"Fixed '{fname}'",
            )

        ax2.set_xticks(x_positions)
        ax2.set_xticklabels(ld_labels, fontsize=9, rotation=30, ha="right")
        ax2.set_xlabel("Normalized Latent Dimension", fontsize=10)
        ax2.set_ylabel("Empirical Batch Variance Var(z_hat)", fontsize=10)
        ax2.set_title("Mean Batch Variance per Latent Dimension (argmin selected)", fontsize=11)
        ax2.legend(loc='best', fontsize=8)

        plt.tight_layout()
        self.log_image(fig, "training_points", subpath="data")
        plt.close(fig)
