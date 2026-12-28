import os
from typing import Any, Dict, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import yaml

import collective_encoder.ce_run_base as crb

_SETTINGS = {
    'module': 'tester',
}


def _to_serializable(val: Any) -> Any:
    """
    Recursively convert tensors, NumPy arrays, and NumPy/PyTorch scalars into
    YAML-safe native Python types.

    Parameters
    ----------
    val : Any
        Arbitrary nested metric value.

    Returns
    -------
    Any
        Native Python representation suitable for ``yaml.safe_dump``.
    """
    if isinstance(val, np.ndarray):
        return val.tolist()
    if hasattr(val, "item"):
        try:
            return val.item()
        except Exception:
            pass
    if isinstance(val, dict):
        return {k: _to_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_serializable(x) for x in val]
    return val


def _resolve_tester_precision(config: dict):
    """
    Resolve evaluation precision from ``config['precision']`` or, when omitted,
    from the loaded model's ``run_config.yaml`` (defaulting to ``'fp64'``).

    Parameters
    ----------
    config : dict
        Tester configuration dictionary.

    Returns
    -------
    tuple of (str, str, torch.dtype)
        ``(canonical_name, pl_precision, model_dtype)``.
    """
    spec = config.get('precision', None)
    if spec is None:
        load_path = config.get('load_network', config.get('load_model', None))
        if load_path and os.path.isfile(os.path.join(load_path, "run_config.yaml")):
            with open(os.path.join(load_path, "run_config.yaml"), "r") as f:
                loaded_cfg = yaml.safe_load(f) or {}
            spec = loaded_cfg.get('precision', None)
    return crb.resolve_precision(spec if spec is not None else 'fp64')


def test(config_path: Optional[str] = None, debug: bool = False) -> Dict[str, Any]:
    """
    Test a collective encoder model based on the provided configuration.

    This function prepares the environment, loads the data module and the model,
    attaches any specified test plotters, runs the evaluation loop, and saves
    all test and plotter metrics to ``metrics.yaml``.

    Parameters
    ----------
    config_path : str, optional
        Path to the tester YAML configuration file. When ``None``, parsed from
        CLI arguments.
    debug : bool, default False
        Whether to enable debug overrides.

    Returns
    -------
    dict of str to Any
        YAML-serializable dictionary of test metrics and plotter metrics.
    """

    config, metargs = crb._prepare(_SETTINGS, config_path=config_path, debug=debug)
    _, pl_precision, model_dtype = _resolve_tester_precision(config)
    prev_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model_dtype)
    try:
        if (
            model_dtype == torch.float32
            and torch.cuda.is_available()
            and not config.get('nogpu', False)
        ):
            torch.set_float32_matmul_precision('high')

        dm = crb.load_datamodule(config, metargs)
        model = crb.load_model(config, metargs, dm)
        if (
            getattr(model, "normIn", False)
            and not bool(getattr(model, "normSet", False))
            and hasattr(model, "set_norm")
            and hasattr(dm, "get_scaler_mean")
        ):
            model.set_norm(dm)
        run_dir = metargs['run_dir']

        ##################################
        testers = config.get('test_plotters') or []
        if isinstance(testers, list) and len(testers) > 0:
            for tester in testers:
                if 'tester_type' in tester:
                    model.add_test_plotter(
                        tester['tester_type'], tester.get('tester_args', None)
                    )
        elif config.get('test_plotter_type', False):
            model.add_test_plotter(
                config['test_plotter_type'], config.get('test_plotter_args', None)
            )

        test_results: Dict[str, Any] = {}
        if isinstance(model, pl.LightningModule):
            model = model.to(dtype=model_dtype)
            trainargs = {
                "log_every_n_steps": 1,
                "default_root_dir": run_dir,
                "precision": pl_precision,
                "logger": False,
            }
            if config.get('nogpu', False):
                trainargs["accelerator"] = "cpu"
            else:
                trainargs["accelerator"] = "auto"
                trainargs["devices"] = "auto"
            trainer = pl.Trainer(**trainargs)
            test_out = trainer.test(model, datamodule=dm)
            if test_out and len(test_out) > 0 and isinstance(test_out[0], dict):
                test_results.update(test_out[0])
        else:
            test_out = model.test(datamodule=dm)
            if isinstance(test_out, dict):
                test_results.update(test_out)

        plotter_metrics = (
            model.get_test_plotter_metrics()
            if hasattr(model, "get_test_plotter_metrics")
            else {}
        )
        if plotter_metrics:
            test_results.update(plotter_metrics)

        serialized = _to_serializable(test_results)
        if serialized:
            metrics_path = os.path.join(run_dir, "metrics.yaml")
            with open(metrics_path, "w") as f:
                yaml.safe_dump(serialized, f)
        return serialized
    finally:
        torch.set_default_dtype(prev_default_dtype)


def main():
    """
    Main entry point for the collective encoder testing.
    """
    test()

if __name__ == "__main__":
    main()





