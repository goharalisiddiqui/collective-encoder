from abc import ABC, abstractmethod

import pytorch_lightning as pl

from collective_encoder.common.module import CEModule


class KLDSchedulerBase(CEModule, ABC):
    """
    Abstract base class for KL divergence (KLD) weight/target schedulers.

    Subclasses define how the maximum KLD value evolves during training and may
    optionally update internal state at the end of each validation epoch.

    Parameters
    ----------
    args : dict, optional
        Dictionary of configuration options for the scheduler.
    **kwargs
        Additional keyword arguments forwarded to ``CEModule``.
    """

    _IDENTIFIER = ""
    _REQUIRED_ARGS = []

    def __init__(self,
                args,
                **kwargs):
        """
        Initialize the KLD scheduler.

        Parameters
        ----------
        args : dict, optional
            Dictionary of configuration options for the scheduler.
        **kwargs
            Additional keyword arguments forwarded to ``CEModule.__init__``.
        """
        super().__init__(args=args, **kwargs)

    @abstractmethod
    def get_kld_max(self) -> float:
        """
        Return the current maximum KLD value from the scheduler.

        Returns
        -------
        float
            The scheduled maximum KLD value for the current training state.

        Raises
        ------
        NotImplementedError
            If not implemented by a subclass.
        """
        raise NotImplementedError("get_kld_max must be implemented by subclasses")

    def on_validation_epoch_end(self, plmodule: pl.LightningModule):
        """
        Update internal scheduler state at the end of each validation epoch.

        Optional hook that subclasses may override to inspect training or
        validation metrics on the Lightning module and adjust the schedule.

        Parameters
        ----------
        plmodule : pytorch_lightning.LightningModule
            The Lightning module currently being trained.
        """
        pass

    def state_dict(self) -> dict:
        """
        Return a dictionary of serializable scalar scheduler state.

        Returns
        -------
        dict of str to float or int
            Mapping of internal scheduler state keys to scalar numeric values.
        """
        return {}

    def load_state_dict(self, state: dict) -> None:
        """
        Restore internal scheduler state from a previously saved state dictionary.

        Parameters
        ----------
        state : dict of str to float or int
            State dictionary produced by :meth:`state_dict`.
        """
        pass
