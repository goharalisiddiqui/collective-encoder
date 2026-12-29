"""CLI runner and orchestrator for Optuna hyperparameter studies in collective_encoder."""

import argparse
import logging
import os
from typing import Any, Dict, Optional

import optuna
from gslibs.utils.common import recursive_update

import collective_encoder.ce_run_base as crb
from collective_encoder.sweep.objective import OptunaObjective
from collective_encoder.sweep.search_space import SearchSpace
from collective_encoder.sweep.visualizer import (
    export_study_visualizations,
    launch_dashboard,
)

_log = logging.getLogger(__name__)

_SETTINGS = {
    "module": "sweep",
}


def _build_sampler(
    sampler_name: str,
    search_space: SearchSpace,
    sampler_kwargs: Dict[str, Any] = None
) -> optuna.samplers.BaseSampler:
    """
    Construct an Optuna sampler instance from its configured name and options.

    Automatically selects :class:`optuna.samplers.GridSampler` when requested
    or when ``search_space`` is grid-compatible, and falls back to
    :class:`optuna.samplers.TPESampler` for unrecognized names.

    Parameters
    ----------
    sampler_name : str
        Name of the sampler (e.g., ``"grid"``, ``"tpe"``, ``"cmaes"``,
        ``"botorch"``, ``"random"``).
    search_space : SearchSpace
        Search space object queried for grid compatibility and discrete grid
        definitions.
    sampler_kwargs : dict of str to Any, optional
        Additional keyword arguments forwarded to the Optuna sampler
        constructor. Default is ``None``.

    Returns
    -------
    optuna.samplers.BaseSampler
        Instantiated Optuna sampler.
    """
    sampler_name = (sampler_name or "tpe").lower()
    kwargs = sampler_kwargs or {}
    if sampler_name in ("grid", "gridsampler"):
        grid = search_space.get_grid_search_space()
        return optuna.samplers.GridSampler(search_space=grid, **kwargs)
    elif sampler_name in ("tpe", "tpesampler"):
        return optuna.samplers.TPESampler(**kwargs)
    elif sampler_name in ("cmaes", "cmaessampler"):
        return optuna.samplers.CmaEsSampler(**kwargs)
    elif sampler_name in ("botorch", "botorchsampler"):
        from optuna.integration import BoTorchSampler
        return BoTorchSampler(**kwargs)
    elif sampler_name in ("random", "randomsampler"):
        return optuna.samplers.RandomSampler(**kwargs)
    else:
        _log.warning(f"Unknown sampler: {sampler_name}, falling back to TPESampler")
        return optuna.samplers.TPESampler(**kwargs)


def _build_pruner(pruner_name: str, pruner_kwargs: Dict[str, Any] = None) -> optuna.pruners.BasePruner:
    """
    Construct an Optuna pruner instance from its configured name and options.

    Parameters
    ----------
    pruner_name : str
        Name of the pruner (e.g., ``"none"``, ``"hyperband"``, ``"median"``,
        ``"percentile"``). Unrecognized or empty names default to
        :class:`optuna.pruners.NopPruner`.
    pruner_kwargs : dict of str to Any, optional
        Additional keyword arguments forwarded to the Optuna pruner
        constructor. Default is ``None``.

    Returns
    -------
    optuna.pruners.BasePruner
        Instantiated Optuna pruner.
    """
    pruner_name = (pruner_name or "none").lower()
    kwargs = pruner_kwargs or {}
    if pruner_name in ("none", "nop", "noppruner"):
        return optuna.pruners.NopPruner()
    elif pruner_name in ("hyperband", "hyperbandpruner"):
        return optuna.pruners.HyperbandPruner(**kwargs)
    elif pruner_name in ("median", "medianpruner"):
        return optuna.pruners.MedianPruner(**kwargs)
    elif pruner_name in ("percentile", "percentilepruner"):
        return optuna.pruners.PercentilePruner(**kwargs)
    else:
        return optuna.pruners.NopPruner()


MAXIMIZE_METRIC_KEYWORDS = {
    "mig", "beta_score", "beta_vae", "factor_score", "factor_vae",
    "dci", "modularity", "explicitness", "sap", "accuracy", "acc",
    "r2", "r_squared", "disentanglement", "score"
}


def infer_metric_direction(metric_name: str) -> str:
    """Infers optimization direction ('maximize' vs 'minimize') from metric name."""
    name_lower = str(metric_name).lower()
    for kw in MAXIMIZE_METRIC_KEYWORDS:
        if kw in name_lower:
            return "maximize"
    return "minimize"


class OptunaStudyRunner:
    """
    Manages Optuna study creation, optimization loop, and report generation.

    Handles creation/loading of the study database, integration with W&B,
    and launching local or slurm-based objective evaluations.

    Parameters
    ----------
    study_config : dict
        Configuration dictionary specifically for the HPO study (e.g., sampler,
        pruner, search space).
    metargs : dict
        Meta arguments containing the runtime directory structure and basic setup.
    """

    def __init__(self, study_config: Dict[str, Any], metargs: Dict[str, Any]):
        """
        Initialize the Optuna study runner, base training config, search space, and objective.

        Parameters
        ----------
        study_config : dict of str to Any
            Configuration dictionary specifying study metadata, storage URI,
            metrics, directions, base training config path, search space,
            sampler, pruner, and execution backend.
        metargs : dict of str to Any
            Runtime metadata arguments including ``"run_dir"``.

        Raises
        ------
        FileNotFoundError
            If ``base_train_config`` is missing from ``study_config`` or does
            not point to an existing file.
        """
        self.config = study_config
        self.metargs = metargs
        self.study_run_dir = metargs["run_dir"]

        # Study name & SQLite storage in study directory
        self.study_name = self.config.get("study_name") or self.config.get("outfolder", "optuna_study")
        default_db_path = os.path.join(self.study_run_dir, "study.db")
        self.storage = self.config.get("storage") or f"sqlite:///{default_db_path}"

        # Study direction / objectives
        raw_metrics = self.config.get("metrics", "val_loss")
        self.metrics = [raw_metrics] if isinstance(raw_metrics, str) else list(raw_metrics)

        self.directions = self.config.get("directions", None)
        if self.directions is None:
            direction = self.config.get("direction", None)
            if direction is not None:
                self.directions = [direction] if isinstance(direction, str) else list(direction)
            else:
                self.directions = [infer_metric_direction(m) for m in self.metrics]
        elif isinstance(self.directions, str):
            self.directions = [self.directions]
        else:
            self.directions = list(self.directions)

        if len(self.directions) != len(self.metrics):
            raise ValueError(
                f"Length of 'directions' ({len(self.directions)}) must match "
                f"length of 'metrics' ({len(self.metrics)})."
            )

        # Base train config
        base_train_config_path = self.config.get("base_train_config", None)
        if not base_train_config_path or not os.path.isfile(base_train_config_path):
            raise FileNotFoundError(f"Base training config file not found: {base_train_config_path}")
        self.base_train_config = crb._read_config(base_train_config_path)

        # Allow study config to override or attach test plotters
        if "test_plotters" in self.config:
            self.base_train_config["test_plotters"] = self.config["test_plotters"]
        if "test_plotter_type" in self.config:
            self.base_train_config["test_plotter_type"] = self.config["test_plotter_type"]
        if "test_plotter_args" in self.config:
            self.base_train_config["test_plotter_args"] = self.config["test_plotter_args"]

        # Search space
        space_dict = self.config.get("search_space", {})
        self.search_space = SearchSpace(space_dict)

        # Sampler & Pruner
        raw_mode = self.config.get("mode", None)
        mode = str(raw_mode).strip().lower() if raw_mode is not None else ""
        raw_sampler = self.config.get("sampler", None)
        explicit_sampler = (
            str(raw_sampler).strip().lower()
            if raw_sampler is not None and str(raw_sampler).strip() != ""
            else None
        )
        if mode == "grid":
            sampler_setting = "grid"
        elif explicit_sampler is not None:
            sampler_setting = explicit_sampler
        elif not mode and self.search_space.is_grid_compatible():
            sampler_setting = "grid"
        else:
            sampler_setting = "tpe"

        raw_pruner = self.config.get("pruner", None)
        if mode == "grid" or sampler_setting in ("grid", "gridsampler"):
            pruner_setting = "none"
        else:
            pruner_setting = raw_pruner if raw_pruner is not None else "none"

        self.sampler = _build_sampler(
            sampler_setting,
            self.search_space,
            self.config.get("sampler_args", {})
        )
        self.pruner = _build_pruner(
            pruner_setting,
            self.config.get("pruner_args", {})
        )

        # Objective
        self.objective = OptunaObjective(
            base_config=self.base_train_config,
            search_space=self.search_space,
            study_run_dir=self.study_run_dir,
            study_name=self.study_name,
            executor=self.config.get("executor", "local"),
            slurm_header_file=self.config.get("slurm_header_file", None),
            slurm_poll_interval=self.config.get("slurm_poll_interval", 10),
            metrics=self.config.get("metrics", "val_loss"),
            pruning_monitor=self.config.get("pruning_monitor", "val_loss"),
            debug=self.config.get("debug", False),
            trials_subfolder=self.config.get("trials_subfolder", "trials"),
            trial_output_to_file=self.config.get("trial_output_to_file", True),
        )

    def create_or_load_study(self) -> optuna.Study:
        """
        Create a new Optuna study or load an existing study from configured storage.

        When ``overwrite`` is enabled in ``self.config``, removes any existing
        SQLite database file and deletes any pre-existing study with the same
        name before creating a fresh study.

        Returns
        -------
        optuna.Study
            The created or loaded Optuna study object.
        """
        if self.config.get("overwrite", False):
            # Clean SQLite database file if overwriting
            if self.storage.startswith("sqlite:///"):
                db_path = self.storage.replace("sqlite:///", "")
                if os.path.isfile(db_path):
                    try:
                        os.remove(db_path)
                    except Exception:
                        pass
            try:
                optuna.delete_study(study_name=self.study_name, storage=self.storage)
            except Exception:
                pass

        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            directions=self.directions,
            sampler=self.sampler,
            pruner=self.pruner,
            load_if_exists=not self.config.get("overwrite", False),
        )
        return study

    def run(self, n_trials: Optional[int] = None, timeout: Optional[int] = None, n_jobs: Optional[int] = None) -> optuna.Study:
        """
        Run the Optuna hyperparameter optimization study and export visualizations.

        Parameters
        ----------
        n_trials : int, optional
            Number of trials to execute. If ``None``, falls back to
            ``self.config["n_trials"]``, the total grid combinations for
            grid-compatible search spaces, or ``20``.
        timeout : int, optional
            Maximum optimization duration in seconds. Defaults to
            ``self.config.get("timeout", None)``.
        n_jobs : int, optional
            Number of parallel worker threads/jobs. Default is ``1``.

        Returns
        -------
        optuna.Study
            The completed Optuna study object.
        """
        study = self.create_or_load_study()

        # Compute default n_trials
        if n_trials is None:
            if "n_trials" in self.config and self.config["n_trials"] is not None:
                n_trials = self.config["n_trials"]
            elif self.search_space.is_grid_compatible():
                n_trials = self.search_space.total_combinations()
            else:
                n_trials = 20

        timeout = timeout if timeout is not None else self.config.get("timeout", None)
        n_jobs = n_jobs if n_jobs is not None else self.config.get("n_jobs", 1)
        if str(self.config.get("executor", "local")).lower() == "local" and int(n_jobs) > 1:
            _log.warning(
                "executor='local' with n_jobs=%s runs trials in threads sharing global "
                "stdout/logging/torch dtype state. Prefer executor='slurm' or n_jobs=1 "
                "for thread-safe execution.",
                n_jobs,
            )

        callbacks = []
        if self.config.get("wandb", False):
            try:
                from optuna.integration.wandb import WeightsAndBiasesCallback
                wandb_kwargs = {
                    "metric_name": self.config.get("metrics", "val_loss"),
                    "project": self.config.get("wandb_project", "information-bottleneck"),
                    "entity": self.config.get("wandb_entity", None),
                }
                callbacks.append(WeightsAndBiasesCallback(**wandb_kwargs))
            except Exception as e:
                _log.warning(f"Could not initialize WeightsAndBiasesCallback: {e}")

        print("\n" + "=" * 65)
        print(f" Starting Optuna Study : {self.study_name}")
        print(f" Study Output Dir      : {self.study_run_dir}")
        print(f" Storage Database      : {self.storage}")
        print(f" Execution Backend     : {self.config.get('executor', 'local').upper()}")
        print(f" Target Trials / Grid  : {n_trials}")
        print(f" Objectives / Metrics  : {self.config.get('metrics', 'val_loss')} ({self.directions})")
        print(f" Sampler               : {type(self.sampler).__name__}")
        print(f" Parallel Workers      : {n_jobs}")
        print("=" * 65 + "\n")

        study.optimize(
            self.objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=n_jobs,
            callbacks=callbacks,
        )

        self.print_summary(study)

        # Generate all static plots and summaries in {study_run_dir}/plots/ for explicitly specified metrics
        plots_output_dir = self.config.get("plot_dir") or os.path.join(self.study_run_dir, "plots")
        export_study_visualizations(
            study=study,
            output_dir=plots_output_dir,
            metrics=self.config.get("metrics", "val_loss"),
            directions=self.directions,
        )

        return study

    def print_summary(self, study: optuna.Study) -> None:
        """
        Print a formatted summary of completed trials and best hyperparameters.

        Parameters
        ----------
        study : optuna.Study
            The Optuna study whose trial statistics and best result(s) will be
            printed to standard output.

        Returns
        -------
        None
        """
        print("\n" + "=" * 65)
        print(f" Optuna Study Completed : {study.study_name}")
        print(f" Total Trials Run       : {len(study.trials)}")

        complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        print(f" Complete Trials        : {len(complete_trials)}")

        if len(self.directions) == 1 and complete_trials:
            best_trial = study.best_trial
            print(f" Best Trial #{best_trial.number} Value: {best_trial.value:.6f}")
            print(" Best Hyperparameters   :")
            for k, v in best_trial.params.items():
                print(f"   - {k}: {v}")
        elif len(self.directions) > 1:
            print(" Best Pareto Trials (Multi-Objective):")
            for t in study.best_trials:
                print(f"   Trial #{t.number}: Values={t.values} Params={t.params}")
        print("=" * 65 + "\n")


def parse_args():
    """
    Parse command-line arguments for the Optuna hyperparameter optimization CLI.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments including study config path, execution
        backend overrides, trial budget, and visualization flags.
    """
    parser = argparse.ArgumentParser(
        description="Run Hyperparameter Optimization studies using Optuna for collective_encoder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", "-c", required=True, type=str, help="Path to Optuna study YAML file")
    parser.add_argument("--base-train-config", type=str, default=None, help="Override path to baseline training YAML config")
    parser.add_argument("--executor", type=str, choices=["local", "slurm"], default=None, help="Execution backend: 'local' (in-process) or 'slurm' (HPC batch queue)")
    parser.add_argument("--slurm-header-file", type=str, default=None, help="Path to #SBATCH header and setup file for Slurm execution")
    parser.add_argument("--slurm-poll-interval", type=int, default=None, help="Seconds between Slurm status checks")
    parser.add_argument("--n-trials", "-n", type=int, default=None, help="Number of trials to execute on this worker")
    parser.add_argument("--timeout", type=int, default=None, help="Maximum execution time in seconds")
    parser.add_argument("--n-jobs", "-j", type=int, default=None, help="Number of parallel local workers / concurrent Slurm jobs")
    parser.add_argument("--storage", type=str, default=None, help="Override database storage URI (e.g. sqlite:///study.db)")
    parser.add_argument("--debug", action="store_true", help="Run fast 2-epoch debug trials")
    parser.add_argument("--plot-only", action="store_true", help="Generate/regenerate static plots without running new trials")
    parser.add_argument("--dashboard", action="store_true", help="Launch optuna-dashboard web UI")
    parser.add_argument("--port", type=int, default=8080, help="Port for optuna-dashboard")
    return parser.parse_args()


def main():
    """
    Entry point for the ``collective-encoder-sweep`` CLI command.

    Loads default and user sweep configurations, applies CLI overrides,
    dispatches ``--plot-only`` or ``--dashboard`` modes when requested, and
    otherwise prepares the study run directory and executes
    :class:`OptunaStudyRunner`.
    """
    args = parse_args()

    # Load defaults and user config via crb (enforcing duplicate-key validation)
    default_config_path = crb.get_default_config_path(_SETTINGS)
    config = crb._read_config(default_config_path) if os.path.isfile(default_config_path) else {}
    user_cfg = crb._read_config(args.config)
    recursive_update(config, user_cfg)

    if args.base_train_config:
        config["base_train_config"] = args.base_train_config
    if args.executor:
        config["executor"] = args.executor
    if args.slurm_header_file:
        config["slurm_header_file"] = args.slurm_header_file
    if args.slurm_poll_interval is not None:
        config["slurm_poll_interval"] = args.slurm_poll_interval
    if args.n_jobs is not None:
        config["n_jobs"] = args.n_jobs
    if args.storage:
        config["storage"] = args.storage
    if args.debug:
        config["debug"] = True

    # If plot-only or dashboard, load study from existing run_dir or storage
    if args.plot_only:
        study_name = config.get("study_name") or config.get("outfolder", "optuna_study")
        study_run_dir = os.path.join(config.get("outpath", "./train_runs/hpo"), f"{config.get('outfolder', 'sweep')}_{config.get('nexp', 1)}")
        storage = config.get("storage") or f"sqlite:///{study_run_dir}/study.db"
        study = optuna.load_study(study_name=study_name, storage=storage)
        plots_output_dir = config.get("plot_dir") or os.path.join(study_run_dir, "plots")
        export_study_visualizations(
            study,
            plots_output_dir,
            metrics=config.get("metrics", "val_loss"),
        )
        print(f"Plots and reports regenerated in: {plots_output_dir}")
        return

    if args.dashboard:
        study_run_dir = os.path.join(config.get("outpath", "./train_runs/hpo"), f"{config.get('outfolder', 'sweep')}_{config.get('nexp', 1)}")
        storage = config.get("storage") or f"sqlite:///{study_run_dir}/study.db"
        launch_dashboard(storage, port=args.port)
        return

    # Clean study directory if overwrite is True
    if config.get("overwrite", False):
        import shutil
        target_stem = config.get("outfolder", "sweep")
        target_nexp = config.get("nexp", 1)
        target_path = config.get("outpath", "./train_runs/hpo")
        target_dir = os.path.join(target_path, f"{target_stem}_{target_nexp}")
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir, ignore_errors=True)
            if os.path.isdir(target_dir):
                for item in os.listdir(target_dir):
                    item_path = os.path.join(target_dir, item)
                    if os.path.isdir(item_path):
                        shutil.rmtree(item_path, ignore_errors=True)
                    else:
                        try:
                            os.remove(item_path)
                        except Exception:
                            pass

    # Normal Study Execution: Prepare study run_dir via crb
    config, metargs = crb.prepare_from_config(config, settings=_SETTINGS, debug=args.debug)

    runner = OptunaStudyRunner(config, metargs)
    runner.run(n_trials=args.n_trials, timeout=args.timeout, n_jobs=config.get("n_jobs", 1))


if __name__ == "__main__":
    main()
