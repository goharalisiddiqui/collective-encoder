import importlib

_REGISTRY = {
        'Fixed': ('collective_encoder.losses.kld_schedulers.fixed', 'KLDFixedScheduler'),
        'Linear': ('collective_encoder.losses.kld_schedulers.linear', 'KLDLinearScheduler'),
        'Auto': ('collective_encoder.losses.kld_schedulers.auto', 'KLDAutoScheduler'),
    }

def KLDResolver(kld_max_type, kld_max_scheduler_args, **kwargs):
    """
    Resolve and instantiate a KLD scheduler by its registered type name.

    Parameters
    ----------
    kld_max_type : str
        Registered scheduler type identifier. Must be one of ``"Fixed"``,
        ``"Linear"``, or ``"Auto"``.
    kld_max_scheduler_args : dict
        Configuration dictionary passed as ``args`` to the resolved scheduler
        constructor.
    **kwargs
        Additional keyword arguments forwarded to the scheduler constructor.

    Returns
    -------
    KLDSchedulerBase
        Instantiated KLD scheduler corresponding to ``kld_max_type``.

    Raises
    ------
    ValueError
        If ``kld_max_type`` is not present in the scheduler registry.
    """
    if kld_max_type not in _REGISTRY:
        raise ValueError(f"Invalid kld_max_type: {kld_max_type}. "
                        f"Must be one of {list(_REGISTRY.keys())}")
    module_name, class_name = _REGISTRY[kld_max_type]
    module = importlib.import_module(module_name)
    kld_scheduler_class = getattr(module, class_name)
    return kld_scheduler_class(args=kld_max_scheduler_args, **kwargs)
