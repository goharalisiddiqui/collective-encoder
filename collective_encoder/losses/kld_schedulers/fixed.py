import pytorch_lightning as pl

from .base import KLDSchedulerBase

class KLDFixedScheduler(KLDSchedulerBase):
    """
    KLD scheduler that maintains a constant maximum KLD value throughout training.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary supporting the following optional key:

        - ``value`` (float, default ``0.0``): Constant maximum KLD value
          returned by ``get_kld_max``.
    **kwargs
        Additional keyword arguments forwarded to ``KLDSchedulerBase``.
    """

    _IDENTIFIER = "KLDFixedScheduler"
    _OPTIONAL_ARGS = {
        "value": 0.0,  # Fixed value for kld_max throughout training
    }

    def __init__(
        self,
        args,
        **kwargs
    ):
        super().__init__(args=args, **kwargs)
    
    def get_kld_max(self) -> float:
        return self.value