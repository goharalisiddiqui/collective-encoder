import copy
import logging
import os
import re
import shlex
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import optuna
import pandas as pd
import yaml
from gslibs.drivers.driverutils.slurm import (
    get_job_state,
    parse_sbatch_header,
    slurm_driver,
)

import collective_encoder.ce_run_base as crb
from collective_encoder.sweep.resolver import ConfigResolver
from collective_encoder.sweep.search_space import SearchSpace
from collective_encoder.trainer import run_training_experiment

_log = logging.getLogger(__name__)

# Backward-compatibility aliases
parse_slurm_header_file = parse_sbatch_header
get_slurm_job_state = get_job_state


def _make_paths_absolute(config: Dict[str, Any]) -> None:
    """
    Resolve relative filesystem paths in known configuration entries in place.

    Converts non-empty relative path strings stored under ``load_datamodule``,
    ``load_model``, ``load_network``, and ``dataset_path`` to absolute paths
    using :func:`os.path.abspath`.

    Parameters
    ----------
    config : dict of str to Any
        Trial or study configuration dictionary modified in place.

    Returns
    -------
    None
    """
    path_keys = ["load_datamodule", "load_model", "load_network", "dataset_path"]
    for k in path_keys:
        if k in config and isinstance(config[k], str) and config[k]:
            if not os.path.isabs(config[k]):
                config[k] = os.path.abspath(config[k])


def extract_metric(metric_name: str, results: Dict[str, Any], test_results: Dict[str, Any]) -> float:
    """
    Extracts a metric value from results/test_results.

    Supports:
      - Direct scalar metric names (e.g. 'val_loss', 'test_mae', 'beta_score')
      - Direct correlation names (e.g. 'C_LL', 'C_LL_abs', 'C_cross_mean', 'C_cross_mean_abs')
      - Named pair elements (e.g. 'C_cross_LD_1_phi', 'C_cross_LD_1_phi_abs')
      - Bracket label indexing (e.g. 'C_cross[LD_1, phi]', 'C_cross[LD_1][phi]')
      - Bracket numerical indexing (e.g. 'C_cross[0, 1]', 'C_cross[0][1]')
      - Absolute value wrappers (e.g. 'abs(C_cross[0, 1])')

    Parameters
    ----------
    metric_name : str
        The name or expression for the metric to extract.
    results : dict
        General result metrics from training.
    test_results : dict
        Specific test metrics (usually populated after model testing).

    Returns
    -------
    float
        The extracted (and possibly processed) metric value.

    Raises
    ------
    KeyError
        If the requested metric cannot be found or matched.

    Raises:
      KeyError: If metric, matrix, or variable label is not found.
      IndexError: If row/column index is out of bounds for the correlation matrix.
    """
    is_abs = False
    name = metric_name.strip()
    if name.startswith("abs(") and name.endswith(")"):
        is_abs = True
        name = name[4:-1].strip()
    elif name.endswith("_abs") and not (isinstance(test_results, dict) and name in test_results):
        is_abs = True
        name = name[:-4].strip()

    # 1. Direct scalar match in results or test_results
    if name == "val_loss":
        val = results.get("val_loss", None)
        if val is not None and isinstance(val, (int, float)):
            return float(abs(val) if is_abs else val)
    if name in results and isinstance(results[name], (int, float)):
        return float(abs(results[name]) if is_abs else results[name])
    if isinstance(test_results, dict) and name in test_results and isinstance(test_results[name], (int, float)):
        return float(abs(test_results[name]) if is_abs else test_results[name])

    # 2. Check for bracket notation: e.g. "C_cross[0, 1]", "C_cross[LD_1, phi]", "C_cross[0][1]"
    bracket_match = re.match(r"^([a-zA-Z0-9_-]+)\[([^\]]+)\](?:\[([^\]]+)\])?$", name)
    if bracket_match:
        base_name = bracket_match.group(1)
        part1 = bracket_match.group(2).strip()
        part2 = bracket_match.group(3).strip() if bracket_match.group(3) else None

        if part2 is None and "," in part1:
            parts = [p.strip() for p in part1.split(",")]
            if len(parts) == 2:
                part1, part2 = parts[0], parts[1]

        # Look for matrix metadata in test_results or results
        matrix_key = f"{base_name}_matrix"
        matrix_data = None
        if isinstance(test_results, dict) and matrix_key in test_results:
            matrix_data = test_results[matrix_key]
        elif matrix_key in results:
            matrix_data = results[matrix_key]

        if matrix_data is not None and isinstance(matrix_data, dict):
            x_labels = matrix_data.get("x_labels", [])
            y_labels = matrix_data.get("y_labels", [])
            mat = np.array(matrix_data.get("matrix", []))

            # Resolve row index
            if part1.isdigit():
                row_idx = int(part1)
                if row_idx < 0 or row_idx >= mat.shape[0]:
                    raise IndexError(
                        f"Row index {row_idx} is out of bounds for matrix '{base_name}' of shape {mat.shape}. "
                        f"Valid row indices are 0..{mat.shape[0] - 1}."
                    )
            elif part1 in x_labels:
                row_idx = x_labels.index(part1)
            else:
                raise KeyError(
                    f"Row variable '{part1}' not found in matrix '{base_name}'. "
                    f"Available row variables: {x_labels} (or numerical indices 0..{len(x_labels)-1})."
                )

            # Resolve col index
            if part2 is not None:
                if part2.isdigit():
                    col_idx = int(part2)
                    if col_idx < 0 or col_idx >= mat.shape[1]:
                        raise IndexError(
                            f"Column index {col_idx} is out of bounds for matrix '{base_name}' of shape {mat.shape}. "
                            f"Valid column indices are 0..{mat.shape[1] - 1}."
                        )
                elif part2 in y_labels:
                    col_idx = y_labels.index(part2)
                else:
                    raise KeyError(
                        f"Column variable '{part2}' not found in matrix '{base_name}'. "
                        f"Available column variables: {y_labels} (or numerical indices 0..{len(y_labels)-1})."
                    )
            else:
                col_idx = 0

            val = float(mat[row_idx, col_idx])
            return float(abs(val) if is_abs else val)

        # Fallback to flattened naming conventions
        alt_key = f"{base_name}_{part1}_{part2}" if part2 else f"{base_name}_{part1}"
        if isinstance(test_results, dict) and alt_key in test_results:
            val = float(test_results[alt_key])
            return float(abs(val) if is_abs else val)

    # 3. Fuzzy/normalized matching (case-insensitive, ignoring underscores)
    if isinstance(test_results, dict):
        norm_target = name.lower().replace("_", "").replace("-", "")
        for k, v in test_results.items():
            if isinstance(v, (int, float)):
                norm_k = k.lower().replace("_", "").replace("-", "")
                if norm_k == norm_target:
                    return float(abs(v) if is_abs else v)

    # 4. Not found -> raise informative error
    avail = list(results.keys()) + (list(test_results.keys()) if isinstance(test_results, dict) else [])
    avail_clean = [k for k in avail if not k.endswith("_matrix")]
    raise KeyError(
        f"Requested metric '{metric_name}' not found in trial results or test results.\n"
        f"Available metrics: {avail_clean}\n"
        f"For correlation matrices, you can select elements using:\n"
        f"  - Named syntax: '<corr_name>_<x_label>_<y_label>' (e.g. 'C_cross_LD_1_phi')\n"
        f"  - Bracket label syntax: '<corr_name>[<x_label>, <y_label>]' (e.g. 'C_cross[LD_1, phi]')\n"
        f"  - Bracket index syntax: '<corr_name>[<row>, <col>]' (e.g. 'C_cross[0, 1]')\n"
        f"  - Absolute value: 'abs(<metric>)' or '<metric>_abs'"
    )


class OptunaObjective:
    """
    Objective function wrapping model training via local execution or Slurm batch submission.

    Constructs complete configurations from the search space, dispatches the training
    job, and extracts the target metric(s) to guide the Optuna optimizer.

    Parameters
    ----------
    base_config : dict
        The base configuration template.
    search_space : SearchSpace
        The instantiated search space defining hyperparameter distributions.
    study_run_dir : str
        Base directory to store all trial outputs.
    study_name : str, optional
        Name of the Optuna study (default: "optuna_study").
    executor : str, optional
        Execution backend: 'local' or 'slurm' (default: "local").
    slurm_header_file : str, optional
        Path to a Slurm header template (required if executor is 'slurm').
    slurm_poll_interval : int, optional
        Interval in seconds to poll Slurm for job completion (default: 10).
    metrics : str or list of str, optional
        The metric(s) to optimize (default: "val_loss").
    pruning_monitor : str, optional
        Metric used for early trial pruning (default: "val_loss").
    debug : bool, optional
        Enable debug logging in trials (default: False).
    trials_subfolder : str, optional
        Subfolder within ``study_run_dir`` for trial outputs (default: "trials").
    trial_output_to_file : bool, optional
        Whether trials should log output to files instead of stdout (default: True).
    """

    def __init__(
        self,
        base_config: Dict[str, Any],
        search_space: SearchSpace,
        study_run_dir: str,
        study_name: str = "optuna_study",
        executor: str = "local",
        slurm_header_file: Optional[str] = None,
        slurm_poll_interval: int = 10,
        metrics: Union[str, List[str]] = "val_loss",
        pruning_monitor: str = "val_loss",
        debug: bool = False,
        trials_subfolder: str = "trials",
        trial_output_to_file: bool = True,
    ):
        """
        Initialize the Optuna objective with training template, search space, and backend settings.

        Parameters
        ----------
        base_config : dict of str to Any
            Base training configuration template to be overridden per trial.
        search_space : SearchSpace
            Search space instance used to sample trial hyperparameters.
        study_run_dir : str
            Root directory where study outputs and trial subdirectories are stored.
        study_name : str, optional
            Name of the Optuna study used in job naming. Default is ``"optuna_study"``.
        executor : str, optional
            Execution backend, either ``"local"`` or ``"slurm"``. Default is ``"local"``.
        slurm_header_file : str, optional
            Path to the Slurm ``#SBATCH`` header template file used when
            ``executor="slurm"``. Default is ``None``.
        slurm_poll_interval : int, optional
            Interval in seconds between Slurm job status checks (clamped to a
            minimum of 2 seconds). Default is ``10``.
        metrics : str or list of str, optional
            Target metric name or list of metric names to extract and optimize.
            Default is ``"val_loss"``.
        pruning_monitor : str, optional
            Metric name monitored for Optuna intermediate pruning, or ``"none"``
            to disable pruning. Default is ``"val_loss"``.
        debug : bool, optional
            Whether to run trials in debug mode. Default is ``False``.
        trials_subfolder : str, optional
            Subdirectory name under ``study_run_dir`` containing individual trial
            runs. Default is ``"trials"``.
        trial_output_to_file : bool, optional
            Whether individual trials redirect stdout/stderr to files.
            Default is ``True``.
        """
        self.base_config = base_config
        self.search_space = search_space
        self.study_run_dir = os.path.abspath(study_run_dir)
        self.study_name = study_name
        self.executor = (executor or "local").lower()
        self.slurm_header_file = slurm_header_file
        self.slurm_poll_interval = max(int(slurm_poll_interval), 2)
        self.metrics = [metrics] if isinstance(metrics, str) else list(metrics)
        self.pruning_monitor = pruning_monitor
        self.debug = debug
        self.trials_subfolder = trials_subfolder
        self.trial_output_to_file = trial_output_to_file

    def __call__(self, trial: optuna.Trial) -> Union[float, Tuple[float, ...]]:
        """
        Execute a single Optuna trial.

        Parameters
        ----------
        trial : optuna.Trial
            The active trial object.

        Returns
        -------
        float or tuple of float
            The objective value(s) for optimization.
        """
        # 1. Sample hyperparameters
        overrides = self.search_space.sample(trial)

        # 2. Resolve final trial configuration
        trial_config = ConfigResolver.apply_overrides(self.base_config, overrides)
        _make_paths_absolute(trial_config)

        trial_outpath = os.path.join(self.study_run_dir, self.trials_subfolder)
        trial_folder_stem = "trial"
        trial_nexp = f"{trial.number:04d}"
        trial_run_dir = os.path.join(trial_outpath, f"{trial_folder_stem}_{trial_nexp}")

        trial_config["outpath"] = trial_outpath
        trial_config["outfolder"] = trial_folder_stem
        trial_config["nexp"] = trial_nexp
        trial_config["overwrite"] = True
        trial_config["output_to_file"] = self.trial_output_to_file
        trial_config["preserve_run_dir"] = True
        if self.debug:
            trial_config["debug"] = True

        # 3. Execution Dispatcher
        if self.executor == "slurm":
            results = self._run_via_slurm(trial, trial_config, trial_run_dir)
        else:
            results = self._run_local(trial, trial_config)

        # 4. Record trial attributes and metrics in database
        trial.set_user_attr("run_dir", results.get("run_dir", trial_run_dir))
        trial.set_user_attr("best_checkpoint_path", results.get("best_checkpoint_path", ""))
        trial.set_user_attr("val_loss", float(results.get("val_loss", float("nan"))))

        test_results = results.get("test_results", {})
        if isinstance(test_results, dict):
            trial.set_user_attr("test_results", test_results)
            for k, v in test_results.items():
                if isinstance(v, (int, float)):
                    trial.set_user_attr(f"test_{k}", float(v))

        # 5. Extract objective metric(s)
        objective_values = [extract_metric(m, results, test_results) for m in self.metrics]
        if len(objective_values) == 1:
            return objective_values[0]
        return tuple(objective_values)

    def _run_local(self, trial: optuna.Trial, trial_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run training in-process on the local machine.

        Parameters
        ----------
        trial : optuna.Trial
            The active trial object.
        trial_config : dict
            The fully resolved configuration for this trial.

        Returns
        -------
        dict
            Results containing metrics and paths from the training run.
        """
        trainer_settings = {"module": "trainer"}
        merged_config: Dict[str, Any] = {}
        default_cfg_path = crb.get_default_config_path(trainer_settings)
        if os.path.isfile(default_cfg_path):
            with open(default_cfg_path, "r") as f:
                merged_config = yaml.safe_load(f) or {}
        from gslibs.utils.common import recursive_update
        recursive_update(merged_config, copy.deepcopy(trial_config))

        orig_stdout = sys.stdout
        orig_stderr = sys.stderr
        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)
        orig_level = root_logger.level
        try:
            config, metargs = crb.prepare_from_config(
                merged_config,
                settings=trainer_settings,
                debug=self.debug,
                explicit_keys=set(trial_config.keys()),
                preserve_run_dir=True,
            )
            run_dir = metargs["run_dir"]
            config_to_save = {
                k: v for k, v in config.items() if k != "_explicit_config_keys"
            }
            with open(os.path.join(run_dir, "run_config.yaml"), "w") as f:
                yaml.safe_dump(config_to_save, f, sort_keys=False)

            results = run_training_experiment(
                config=config,
                metargs=metargs,
                trial=trial if self.pruning_monitor != "none" else None,
                pruning_monitor=self.pruning_monitor,
            )
            return results
        except optuna.exceptions.TrialPruned:
            raise
        except Exception as e:
            _log.error(f"Trial {trial.number} failed locally with error: {e}", exc_info=True)
            raise e
        finally:
            cur_handlers = list(root_logger.handlers)
            for h in cur_handlers:
                if h not in orig_handlers:
                    try:
                        root_logger.removeHandler(h)
                    except Exception:
                        pass
                    try:
                        h.flush()
                    except Exception:
                        pass
                    try:
                        h.close()
                    except Exception:
                        pass
            root_logger.handlers = list(orig_handlers)
            root_logger.setLevel(orig_level)

            cur_stdout = sys.stdout
            cur_stderr = sys.stderr
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            for stream in {cur_stdout, cur_stderr}:
                if stream is not None and stream not in (orig_stdout, orig_stderr):
                    try:
                        stream.flush()
                    except Exception:
                        pass
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _run_via_slurm(self, trial: optuna.Trial, trial_config: Dict[str, Any], trial_run_dir: str) -> Dict[str, Any]:
        """
        Submit the trial to a Slurm batch queue and monitor until completion.

        Parameters
        ----------
        trial : optuna.Trial
            The active trial object.
        trial_config : dict
            The fully resolved configuration for this trial.
        trial_run_dir : str
            The output directory for this trial's logs and checkpoints.

        Returns
        -------
        dict
            Results extracted from the completed trial's output.
        """
        trial_config_dir = os.path.join(self.study_run_dir, "trial_configs")
        os.makedirs(trial_config_dir, exist_ok=True)
        trial_config_file = os.path.join(trial_config_dir, f"trial_{trial.number:04d}.yaml")
        with open(trial_config_file, "w") as f:
            yaml.safe_dump(trial_config, f)

        # Staging directory for slurm scripts and logs
        slurm_job_dir = os.path.join(self.study_run_dir, "slurm_jobs", f"trial_{trial.number:04d}")
        os.makedirs(slurm_job_dir, exist_ok=True)

        # Initialize driver directly from header file using gslibs
        header_path = (
            os.path.abspath(self.slurm_header_file)
            if self.slurm_header_file
            else self.slurm_header_file
        )
        driver = slurm_driver.from_header_file(
            header_path=header_path,
            job_name=f"{self.study_name}_t{trial.number:04d}",
            run_dir=slurm_job_dir,
        )

        # Ensure job executes from working directory with the active virtualenv / CLI binary
        driver.add_command(f"cd {shlex.quote(os.path.abspath(os.getcwd()))}")
        venv_dir = os.environ.get("VIRTUAL_ENV")
        activate_script = os.path.join(venv_dir, "bin", "activate") if venv_dir else ""
        if activate_script and os.path.isfile(activate_script):
            driver.add_command(f"source {shlex.quote(activate_script)}")
        train_bin = os.path.join(os.path.dirname(sys.executable), "collective-encoder-train")
        train_cmd = shlex.quote(train_bin) if os.path.isfile(train_bin) else "collective-encoder-train"
        driver.add_command(f"{train_cmd} --config {shlex.quote(os.path.abspath(trial_config_file))}")

        _log.info(f"Submitting Slurm job for Trial {trial.number} from {slurm_job_dir}")
        job_id = driver.submit_slurm()
        trial.set_user_attr("slurm_job_id", str(job_id))
        _log.info(f"Trial {trial.number} submitted to Slurm with Job ID {job_id}")

        # Wait for completion using gslibs lifecycle management
        final_status = driver.wait(poll_interval=self.slurm_poll_interval)
        trial.set_user_attr("slurm_final_status", final_status)
        _log.info(f"Trial {trial.number} (Slurm Job {job_id}) completed with status: {final_status}")

        if not driver.is_successful():
            raise RuntimeError(f"Slurm Job {job_id} for Trial {trial.number} finished with state: {final_status}")

        # Read results from metrics.yaml (or fallback to csv_logs)
        return self._read_trial_metrics(trial_run_dir)

    def _read_trial_metrics(self, trial_run_dir: str) -> Dict[str, Any]:
        """
        Read trial metrics from metrics.yaml with an automatic fallback to csv_logs.

        Parameters
        ----------
        trial_run_dir : str
            The output directory containing the trial's metrics.

        Returns
        -------
        dict
            A dictionary containing the parsed metrics.
        """
        metrics_path = os.path.join(trial_run_dir, "metrics.yaml")
        if os.path.isfile(metrics_path) and os.path.getsize(metrics_path) > 0:
            with open(metrics_path, "r") as f:
                results = yaml.safe_load(f) or {}
            if "val_loss" in results and results["val_loss"] is not None:
                return results

        # Robust Fallback: Extract best metrics from csv_logs
        best_val = float("inf")
        test_results = {}
        remaining_metrics = {}
        csv_dir = os.path.join(trial_run_dir, "csv_logs")
        if os.path.isdir(csv_dir):
            for root, _, files in os.walk(csv_dir):
                for fname in files:
                    if fname.endswith("metrics.csv"):
                        csv_file = os.path.join(root, fname)
                        try:
                            df = pd.read_csv(csv_file)
                            if "val_loss" in df.columns:
                                v_clean = df["val_loss"].dropna()
                                if not v_clean.empty:
                                    best_idx = v_clean.idxmin()
                                    best_val = float(v_clean.min())
                                    for c in df.columns:
                                        val_at_best = df.loc[best_idx, c]
                                        if pd.notna(val_at_best):
                                            try:
                                                remaining_metrics[c] = float(val_at_best)
                                            except (TypeError, ValueError):
                                                pass
                            for c in df.columns:
                                if c.startswith("test_"):
                                    t_clean = df[c].dropna()
                                    if not t_clean.empty:
                                        test_results[c[5:]] = float(t_clean.iloc[-1])

                        except Exception:
                            pass

        return {
            **remaining_metrics,
            "val_loss": best_val,
            "run_dir": trial_run_dir,
            "best_checkpoint_path": os.path.join(trial_run_dir, "checkpoints", "best.ckpt"),
            "test_results": test_results,
        }
