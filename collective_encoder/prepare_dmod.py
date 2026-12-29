import logging
import os
from typing import Optional

import torch
import yaml

import collective_encoder.ce_run_base as crb

_log = logging.getLogger(__name__)

_SETTINGS = {
    'module': 'dmod',
}


def prepare_dmod(config_path: Optional[str] = None, debug: bool = False) -> None:
    """
    Prepare a new datamodule or run external data analysers on a previously saved datamodule.

    When ``load_datamodule`` is omitted from the configuration, this function builds
    a new datamodule, optionally runs top-level ``data_analysers``, and serializes
    the prepared datamodule to ``datamodule.pth`` alongside ``config.yaml``.
    When ``load_datamodule`` is specified, it loads the saved datamodule, runs any
    configured top-level ``data_analysers`` writing results into the current run
    directory, and saves ``config.yaml`` without re-saving ``datamodule.pth``.

    Parameters
    ----------
    config_path : str, optional
        Path to the YAML configuration file. When ``None``, parsed from CLI arguments.
    debug : bool, default False
        Whether to enable debug mode overrides.
    """
    config, metargs = crb._prepare(_SETTINGS, config_path=config_path, debug=debug)
    precision_name, _, data_dtype = crb.resolve_precision(
        config.get('precision', 'fp64')
    )
    prev_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(data_dtype)
    try:
        _log.info(
            "DataModule preparation precision: %s (tensor_dtype=%s)",
            precision_name,
            data_dtype,
        )
        dm = crb.load_datamodule(config, metargs)
        run_dir = metargs['run_dir']
        is_loaded = config.get('load_datamodule') is not None
        ext_analysers = config.get('data_analysers')

        ##################################
        # External analysis and saving
        ##################################
        if ext_analysers:
            dm.ext_analyse_data(data_analysers=ext_analysers, metargs=metargs)

        if not is_loaded:
            torch.save(dm, os.path.join(run_dir, "datamodule.pth"))
        elif not ext_analysers:
            _log.warning(
                "load_datamodule was specified without 'data_analysers'; "
                "no analysis was executed and datamodule.pth was not re-saved."
            )

        clean_config = {
            k: v for k, v in config.items() if k != "_explicit_config_keys"
        }
        with open(os.path.join(run_dir, "config.yaml"), 'w') as f:
            yaml.safe_dump({**clean_config, **metargs}, f, sort_keys=False)
    finally:
        torch.set_default_dtype(prev_default_dtype)


def main() -> None:
    """
    Main entry point for preparing or analysing a datamodule.
    """
    prepare_dmod()


if __name__ == "__main__":
    main()
