import pytorch_lightning as pl

from .base import KLDSchedulerBase


class KLDLinearScheduler(KLDSchedulerBase):
    """
    KLD scheduler that linearly interpolates the maximum KLD value across epochs.

    Returns ``start_value`` prior to ``start_epoch``, ``end_value`` after
    ``end_epoch``, and linearly interpolates between the two over the interval
    ``[start_epoch, end_epoch]``. The internal epoch counter starts at ``1``
    and is incremented at the end of each validation epoch.

    Parameters
    ----------
    args : dict
        Configuration dictionary requiring the following keys:

        - ``start_value`` (float): Maximum KLD value at and before
          ``start_epoch``.
        - ``end_value`` (float): Maximum KLD value at and after ``end_epoch``.
        - ``start_epoch`` (int): Epoch at which linear interpolation begins.
        - ``end_epoch`` (int): Epoch at which linear interpolation ends (must
          be strictly greater than ``start_epoch``).
    **kwargs
        Additional keyword arguments forwarded to ``KLDSchedulerBase``.

    Raises
    ------
    ValueError
        If ``start_epoch >= end_epoch``.
    """

    _IDENTIFIER = "KLDLinearScheduler"
    _REQUIRED_ARGS = ['start_value', 'end_value', 'start_epoch', 'end_epoch']

    def __init__(
        self,
        args,
        **kwargs
    ):
        super().__init__(args=args, **kwargs)
        if self.start_epoch >= self.end_epoch:
            self.raise_error("start_epoch must be less than end_epoch")
        self.epoch = 1

    def on_validation_epoch_end(self, plmodule: pl.LightningModule):
        if plmodule is None:
            self.epoch += 1
            return
        if "_trainer" in getattr(plmodule, "__dict__", {}) or isinstance(
            plmodule, pl.LightningModule
        ):
            trainer = getattr(plmodule, "_trainer", None)
        else:
            try:
                trainer = getattr(plmodule, "trainer", None)
            except RuntimeError:
                trainer = None
        if trainer is None:
            self.epoch += 1
            return
        if getattr(trainer, "sanity_checking", False):
            return
        current_epoch = getattr(trainer, "current_epoch", None)
        if current_epoch is not None:
            # trainer.current_epoch is 0-indexed for the epoch just finishing;
            # the upcoming 1-indexed epoch is current_epoch + 2.
            self.epoch = int(current_epoch) + 2
        else:
            self.epoch += 1

    def get_kld_max(self) -> float:
        epoch = self.epoch

        if epoch < self.start_epoch:
            return self.start_value
        elif epoch > self.end_epoch:
            return self.end_value
        else:
            progress = (epoch - self.start_epoch) / (self.end_epoch - self.start_epoch)
            return self.start_value + progress * (self.end_value - self.start_value)

    def state_dict(self) -> dict:
        return {"epoch": int(self.epoch)}

    def load_state_dict(self, state: dict) -> None:
        if "epoch" in state:
            self.epoch = int(state["epoch"])
