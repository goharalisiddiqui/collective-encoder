import copy
import logging
import os
from abc import ABC
from typing import Any, Dict, List, Union

import numpy as np
from gslibs.utils.filesystem import create_rundir

from collective_encoder import EXECUTION_DIR
from collective_encoder.common.config_check import validate_required_fields


class CEModule(ABC):
    """
    Mixin base class for collective encoder modules.

    Provides declarative argument validation via ``_REQUIRED_ARGS`` and
    ``_OPTIONAL_ARGS``, structured logging via Python's :mod:`logging` module,
    and run-directory / result-logging utilities shared across the framework.

    Parameters
    ----------
    args : dict of str to float or int or str, optional
        Configuration dictionary validated against ``_REQUIRED_ARGS`` and
        populated with defaults from ``_OPTIONAL_ARGS``.
    **kwargs : Any
        Runtime metadata keyword arguments such as ``verbose``,
        ``root_logger_name``, and ``run_dir``.
    """
    _IDENTIFIER: str = None
    _REQUIRED_ARGS: List[str] = []
    _OPTIONAL_ARGS: Dict[str, Any] = {}
    _NO_LOG_ARGS: List[str] = []

    def __init__(self, args: Dict[str, Union[float, int, str]] = None, **kwargs):
        """
        Initialize the module, validate configuration arguments, and set up logging.

        Parameters
        ----------
        args : dict of str to float or int or str, optional
            Configuration dictionary validated against ``_REQUIRED_ARGS`` and
            populated with defaults from ``_OPTIONAL_ARGS``. Defaults to ``None``
            (treated as an empty dictionary).
        **kwargs : Any
            Runtime metadata keyword arguments:

            - ``verbose`` (bool or str): Logging verbosity level (default ``"INFO"``).
            - ``root_logger_name`` (str): Root logger prefix (default ``"collective_encoder"``).
            - ``run_dir`` (str or None): Base directory for run outputs (default ``None``).

        Raises
        ------
        ValueError
            If any key listed in ``_REQUIRED_ARGS`` is missing from ``args``.
        """
        args = dict(args) if args is not None else {}
        self.verbose_level = kwargs.get("verbose", "INFO")
        self.verbose = (
            self.verbose_level is True
            or (
                isinstance(self.verbose_level, str)
                and self.verbose_level.upper() in {"INFO", "DEBUG"}
            )
        )
        root_logger_name = kwargs.get("root_logger_name", "collective_encoder")
        self.run_dir = kwargs.get("run_dir", None)
        self.run_args = kwargs
        self.args = args

        # Use _ce_log to avoid shadowing pl.LightningModule's self.logger property
        # when CEModule is mixed into Lightning classes.
        self._ce_log = logging.getLogger(root_logger_name + "." + self.__class__.__name__)
        self._print_init_banner()

        if self._REQUIRED_ARGS is not None:
            res = validate_required_fields(args, fields=self._REQUIRED_ARGS)
            if isinstance(res, list):
                self.raise_error(f"Missing required args: {res} in {self.__class__.__name__} initialization.")

        for key, default_value in self._OPTIONAL_ARGS.items():
            if key not in args:
                args[key] = copy.deepcopy(default_value)
        for key in args:
            if key in self._OPTIONAL_ARGS or key in self._REQUIRED_ARGS:
                self.__setattr__(key, args[key])
            else:
                self.log_warn(f"Unrecognized argument '{key}' passed to {self.__class__.__name__} initialization.")

    def _print_init_banner(self):
        """
        Log an initialization banner and filtered initialization arguments.

        Arguments whose keys appear in ``_NO_LOG_ARGS`` are omitted from the
        logged output. No-op when ``self.verbose`` is ``False``.
        """
        if self.verbose:
            self._ce_log.info("=" * 80)
            self._ce_log.info("[Initializing module: %s]", self.__class__.__name__)
            self._ce_log.info("=" * 80)
            logged_args = {
                k: v for k, v in self.args.items() if k not in self._NO_LOG_ARGS
            }
            self.ce_log_dict("Initialization args", logged_args, indent=2)

    def _create_dir(self,
                    name: str,
                    var_name: str = None,
                    use_existing: bool = False,
                    in_exec_dir: bool = False,
                    base_type: str = "run"
                    ) -> None:
        """
        Create a directory under a selected base path and assign its path to an attribute.

        Parameters
        ----------
        name : str
            Name (or relative/absolute path) of the directory to create.
        var_name : str, optional
            Name of the instance attribute to store the resulting directory path.
            If ``None``, defaults to ``name``.
        use_existing : bool, optional
            If ``True``, reuse the directory when it already exists instead of
            creating a new numbered directory. Defaults to ``False``.
        in_exec_dir : bool, optional
            Deprecated backward-compatibility flag; when ``True``, overrides
            ``base_type`` to ``"exec"``. Defaults to ``False``.
        base_type : str, optional
            Base path mode: ``"run"`` (uses ``self.run_dir``), ``"exec"`` or
            ``"execution"`` (uses ``EXECUTION_DIR``), or ``"abs"`` / ``"absolute"``
            (treats ``name`` as an absolute path). Defaults to ``"run"``.
        """
        _BASE_PATH_MODEL = {
            "run": self.run_dir or "",
            "exec": EXECUTION_DIR,
            "execution": EXECUTION_DIR,
            "abs": "",
            "absolute": "",
        }
        if var_name is None:
            var_name = name

        if in_exec_dir: # backward compatibility
            base_type = "exec"
        base_dir = _BASE_PATH_MODEL.get(base_type, "") or ""
        dir_path = os.path.join(base_dir, name)

        if not os.path.exists(dir_path) or use_existing:
            os.makedirs(dir_path, exist_ok=True)
        else:
            stem = os.path.basename(dir_path)
            dir_path = create_rundir(path=os.path.dirname(dir_path),
                        stem=stem,
                        nexp=1,
                        overwrite=False)
        self.log_info(f"Created directory: {dir_path}")
        if hasattr(self, var_name):
            self.log_warn(f"Overwriting existing attribute '{var_name}' with new directory path.")
        self.__setattr__(var_name, dir_path)

    def safe_create_dir(self, dir_path: str) -> str:
        """
        Create a directory without overwriting an existing one and log the action.

        If ``dir_path`` already exists, a new uniquely numbered directory is
        created via :func:`gslibs.utils.filesystem.create_rundir`.

        Parameters
        ----------
        dir_path : str
            Target directory path to create.

        Returns
        -------
        str
            Path to the created directory.
        """
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
        else:
            stem = os.path.basename(dir_path)
            dir_path = create_rundir(path=os.path.dirname(dir_path),
                        stem=stem,
                        nexp=1,
                        overwrite=False)
        self.log_info(f"Created directory: {dir_path}")
        return dir_path

    def create_results_dir(self):
        """
        Create the module's ``results`` subdirectory and store its path in ``self.results_dir``.
        """
        self._create_dir("results", var_name="results_dir")

    def create_results_file(self):
        """
        Initialize the ``results.txt`` file path inside ``self.results_dir``.

        Creates ``self.results_dir`` first if it does not yet exist and sets
        ``self.results_file``.
        """
        if not hasattr(self, "results_dir"):
            self.create_results_dir()
        self.results_file = os.path.join(self.results_dir, "results.txt")

    def log_result_msg(self, res: str) -> None:
        """
        Log a result message at INFO level and append it to ``self.results_file``.

        Parameters
        ----------
        res : str
            Formatted result line to log and append to the results file.
        """
        self.log_info(res)
        if not hasattr(self, "results_file"):
            self.create_results_file()
        with open(self.results_file, "a") as f:
            f.write(res + "\n")

    def save_npy(self, arr: np.ndarray, label: str) -> None:
        """
        Save a NumPy array to ``self.results_dir`` as a ``.npy`` file.

        Parameters
        ----------
        arr : numpy.ndarray
            Array to save.
        label : str
            Label used to construct the lowercase underscore-separated filename.
        """
        if not hasattr(self, "results_dir"):
            self.create_results_dir()
        npy_path = os.path.join(self.results_dir, f"{label.lower().replace(' ', '_')}.npy")
        np.save(npy_path, arr)
        self.log_result_msg(f"@@ Saved {label} to {npy_path}")

    def log_result(self, res: Union[str, float, int, list, np.ndarray, Dict],
                label: str = None, save_bin: bool = True) -> None:
        """
        Format and record a result value to the log and results file.

        Supports strings, scalars, lists, NumPy arrays (optionally persisted as
        ``.npy``), dictionaries, and arbitrary objects.

        Parameters
        ----------
        res : str or float or int or list or numpy.ndarray or dict
            Result value to format and log.
        label : str, optional
            Descriptive label for the logged result. Defaults to ``None``.
        save_bin : bool, optional
            When ``res`` is a :class:`numpy.ndarray` and ``save_bin`` is ``True``,
            also save the array as a ``.npy`` file via :meth:`save_npy`.
            Defaults to ``True``.
        """
        if isinstance(res, str):
            self.log_result_msg(f"{label}: {res}" if label else res)
        elif isinstance(res, (float, int)):
            self.log_result_msg(f"{label}: {res}" if label else str(res))
        elif isinstance(res, list):
            self.log_result_msg("-"*40)
            n_items = len(res)
            res_str = "\n".join(str(r) for r in res)
            if not label:
                label = "Unnamed List"
            self.log_result_msg(f"{label} (size: {n_items}):\n{res_str}")
            self.log_result_msg("-"*40)
        elif isinstance(res, np.ndarray):
            self.log_result_msg("-"*40)
            res_str = np.array2string(res,
                                    max_line_width=1000,
                                    precision=4,
                                    threshold=1000,
                                    suppress_small=True)
            if not label:
                label = "Unnamed Array"
            self.log_result_msg(f"{label} (shape: {res.shape}):\n{res_str}")
            if save_bin:
                self.save_npy(res, label)
            self.log_result_msg("-"*40)
        elif isinstance(res, dict):
            self.log_result_msg("-"*40)
            res_str = "\n".join(f"{k}: {v}" for k, v in res.items())
            if not label:
                label = "Unnamed Dict"
            self.log_result_msg(f"{label} (size: {len(res)}):\n{res_str}")
            self.log_result_msg("-"*40)
        else:
            self.log_result_msg(f"{label}: {res}" if label else str(res))


    def get_args(self) -> Dict[str, Any]:
        """
        Return the configuration dictionary used to initialize this module.

        Returns
        -------
        dict of str to Any
            Configuration arguments dictionary (including populated defaults).
        """
        return self.args

    def get_run_args(self) -> Dict[str, Any]:
        """
        Return the runtime metadata keyword arguments passed to this module.

        Returns
        -------
        dict of str to Any
            Runtime keyword arguments (e.g., ``verbose``, ``root_logger_name``,
            ``run_dir``) suitable for forwarding to child :class:`CEModule` instances.
        """
        return self.run_args

    def warn(self, message: str) -> None:
        """
        Emit a WARNING-level log message.

        Parameters
        ----------
        message : str
            Warning message to log.
        """
        self._ce_log.warning(message)

    def log_error(self, message: str) -> None:
        """
        Emit an ERROR-level log message.

        Parameters
        ----------
        message : str
            Error message to log.
        """
        self._ce_log.error(message)

    def log_info(self, message: str) -> None:
        """
        Emit an INFO-level log message when ``self.verbose`` is ``True``.

        Parameters
        ----------
        message : str
            Informational message to log.
        """
        if self.verbose:
            self._ce_log.info(message)

    def log_debug(self, message: str) -> None:
        """
        Emit a DEBUG-level log message.

        Parameters
        ----------
        message : str
            Debug message to log.
        """
        self._ce_log.debug(message)

    def log_exception(self, message: str, exc: Exception = ValueError) -> None:
        """
        Emit an ERROR-level log message with exception information.

        Parameters
        ----------
        message : str
            Error message to log.
        exc : Exception or type, optional
            Exception object or class passed to ``exc_info``. Defaults to ``ValueError``.
        """
        self._ce_log.error(message, exc_info=exc)

    def log_warn(self, message: str, once=False) -> None:
        """
        Emit a WARNING-level log message, optionally deduplicated per instance.

        Parameters
        ----------
        message : str
            Warning message to log.
        once : bool, optional
            If ``True``, emit each distinct ``message`` only once for this module
            instance. Defaults to ``False``.
        """
        if once:
            if not hasattr(self, "_warned_messages"):
                self._warned_messages = set()
            if message not in self._warned_messages:
                self._warned_messages.add(message)
                self._ce_log.warning(message)
        else:
            self._ce_log.warning(message)

    def log_msg(self, message: str) -> None:
        """
        Emit an INFO-level log message (no-op when ``verbose=False``).

        Parameters
        ----------
        message : str
            Informational message to log.
        """
        self.log_info(message)

    def ce_log_list(self, message: str, values: List[Any]) -> None:
        """
        Emit an INFO-level log message followed by each item in ``values``.

        Parameters
        ----------
        message : str
            Header line printed before the list items.
        values : list of Any
            Sequence of values to log line by line.
        """
        if self.verbose:
            self._ce_log.info("%s:", message)
            for v in values:
                self._ce_log.info("    %s", v)
            self._ce_log.info("End - %s", message)

    def raise_error(self, message: str, error_type: type = ValueError) -> None:
        """
        Emit an ERROR-level log message with traceback context and raise an exception.

        Parameters
        ----------
        message : str
            Error message to log and pass to the raised exception.
        error_type : type, optional
            Exception class to instantiate and raise. Defaults to ``ValueError``.

        Raises
        ------
        Exception
            Instance of ``error_type`` initialized with ``message``.
        """
        self._ce_log.exception(message, exc_info=error_type(message))
        raise error_type(message)

    def ce_log_dict(self, message: str, data: Dict[str, Any], indent: int = 2) -> None:
        """
        Emit ``message`` followed by each key-value pair in ``data``, indented.

        Nested dicts are printed with an extra level of indentation so the
        structure is immediately visible in the log output.

        Parameters
        ----------
        message : str
            Header line printed before the dict contents.
        data : dict of str to Any
            The dictionary to log.
        indent : int, optional
            Number of spaces per nesting level. Defaults to ``2``.
        """
        if not self.verbose:
            return

        def _emit(d: Dict[str, Any], level: int) -> None:
            pad = " " * (indent * level)
            for k, v in d.items():
                if isinstance(v, dict):
                    self._ce_log.info("%s%s:", pad, k)
                    _emit(v, level + 1)
                else:
                    self._ce_log.info("%s%s = %s", pad, k, v)

        self._ce_log.info(message)
        _emit(data, level=1)


    def get_identifier(self) -> str:
        """
        Return the identifier string for this module.

        Returns
        -------
        str
            The class-level ``_IDENTIFIER`` string.
        """
        return self._IDENTIFIER

    @classmethod
    def get_required_args(cls) -> List[str]:
        """
        Return a copy of the required configuration keys for this module class.

        Returns
        -------
        list of str
            Copy of ``cls._REQUIRED_ARGS``.
        """
        return list(cls._REQUIRED_ARGS or [])

    @classmethod
    def get_optional_args(cls) -> Dict[str, Any]:
        """
        Return a copy of the optional configuration keys and defaults for this module class.

        Returns
        -------
        dict of str to Any
            Copy of ``cls._OPTIONAL_ARGS``.
        """
        return dict(cls._OPTIONAL_ARGS or {})
