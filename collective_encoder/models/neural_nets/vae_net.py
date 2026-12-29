from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from collective_encoder.losses.bond_deviation import CELossBondDeviation
from collective_encoder.losses.kld_resolver import create_kld_loss
from collective_encoder.losses.nll import CELossNLL
from collective_encoder.losses.steric import CELossSteric
from collective_encoder.models.neural_nets.ae_base import AEBase
from collective_encoder.models.neural_nets.modules.variational_nn import VariationalNN

EPSILON = 1e-7


class VAE(AEBase):
    """Variational Autoencoder (VAE) for dense feature representations.

    Uses probabilistic :class:`VariationalNN` encoder and decoder networks that
    parameterize Gaussian mean and log-variance tensors, trained with a
    negative log-likelihood reconstruction loss (:class:`CELossNLL`) and a
    configurable KL divergence regularizer weighted by ``beta``. Optionally
    incorporates bond-deviation and steric-clash physical losses.
    """

    _IDENTIFIER = "VAE"
    _COMPATIBLE_DATASETS = ["DEFAULT", "DISTANCES", "SOAP", "SOAP_PS"]
    _OPTIONAL_ARGS = AEBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "beta": 1.0,  # Weight for the KL divergence term in the loss function
        "kld_type": "gaussian",  # Prior distribution for the latent space (supports 'gaussian', 'gaussian_mixture')
        "kld_args": None,  # Additional arguments for the KLD loss (e.g., number of components for Gaussian Mixture)
        "use_bond_deviation_loss": False,  # Whether to include a bond deviation loss based on bonded atom pairs
        "use_steric_loss": False,
        "bond_deviation_weight": 1.0,
        "steric_weight": 1.0,
        "atomic_numbers": None,
        "bond_indices": None,
    })

    @staticmethod
    def extract_args_from_datamodule(datamodule, args) -> dict:
        args = AEBase.extract_args_from_datamodule(datamodule, args)
        if args.get("use_bond_deviation_loss", False) or args.get("use_steric_loss", False):
            args['atomic_numbers'] = datamodule.get_atns()
            args['bond_indices'] = datamodule.get_bond_indices()
        return args

    def __init__(self,
                args: Dict[str, Any] = None,
                **kwargs
                ):
        self.save_hyperparameters()
        super().__init__(args=args, **kwargs)

        if self.kld_type == 'nflow':
            if self.kld_args is None:
                self.kld_args = {}
            self.kld_args['latent_dim'] = self.latent_dim

        self.losses = torch.nn.ModuleDict({
            "rec_loss": CELossNLL({}, **kwargs),
            "reg_loss": create_kld_loss(self.kld_type, self.kld_args, **kwargs),
        })
        if self.use_bond_deviation_loss:
            self.losses["bond_deviation_loss"] = CELossBondDeviation({
                "atomic_numbers": self.atomic_numbers,
                "bond_indices": self.bond_indices,
            }, **kwargs)
        if self.use_steric_loss:
            self.losses["steric_loss"] = CELossSteric({
                "atomic_numbers": self.atomic_numbers,
                "bond_indices": self.bond_indices,
            }, **kwargs)

    def get_metad_output(self, latent: Any, meta: Dict[str, torch.Tensor]) -> torch.Tensor:
        # For metaD we use only use the mean of the latent distribution
        mean, logvar = latent
        return mean

    def aggregate_losses(self, losses):
        loss = losses['rec_loss'] + self.beta * losses['reg_loss']
        if "bond_deviation_loss" in losses:
            loss = loss + self.bond_deviation_weight * losses["bond_deviation_loss"]
        if "steric_loss" in losses:
            loss = loss + self.steric_weight * losses["steric_loss"]
        return loss

    def print_hparams(self):
        super().print_hparams()
        self.ce_log_dict("VAE hparams:", self.args)

    def init_network(self):
        self.encoder_net = VariationalNN(layers=self.encoder_network,
                                        batch_norm=self.batch_norm,
                                        activation=self.activation,
                                        activation_args=self.activation_args)
        self.decoder_net = VariationalNN(layers=self.decoder_network,
                                        batch_norm=self.batch_norm,
                                        activation=self.activation,
                                        activation_args=self.activation_args)

    def encoder(self, x):
        mu, logvar = self.encoder_net(x)
        return (mu, logvar), {}

    def decoder(self, z):
        mu_x, logvar_x = self.decoder_net(z)
        x_out = self.reparametrize_multivariate(mu_x, logvar_x)
        return x_out, {"mu_x": mu_x, "logvar_x": logvar_x}

    def latent_to_decoder_input(self, latent: Tuple[torch.Tensor, torch.Tensor]):
        mu_latent, logvar_latent = latent
        z = self.reparametrize_multivariate(mu_latent, logvar_latent)
        return z, {"mu_latent": mu_latent, "logvar_latent": logvar_latent, "z_sample": z}

    def on_validation_epoch_end(self):
        """
        Notify the KL divergence regularizer at the end of each validation epoch.

        PyTorch Lightning lifecycle hook that delegates to
        ``self.losses['reg_loss'].on_validation_epoch_end(self)`` so adaptive
        KLD schedulers (such as ``"Auto"``) can update their scheduling state.
        """
        self.losses['reg_loss'].on_validation_epoch_end(self) # FIXME: Find better way to call this, The KLDScheduler "Auto" need to know when the validation epoch ends

    def plot_avg_sigma(self, latent_logvar):
        """
        Compute and log the mean latent standard deviation per latent dimension.

        Parameters
        ----------
        latent_logvar : numpy.ndarray
            Array of latent log-variance values of shape ``(N, latent_dim)``.
        """
        ld_mean = np.mean(np.exp(0.5 * latent_logvar), axis=0)
        lines = ["Avg. Sigma per LD:"] + [f"  LD {i}: {ld_mean[i]}" for i in range(len(ld_mean))]
        self.log_msg("\n".join(lines))

    def get_latent(self, data):
        data = self.normalize(data)
        (latent_mu, latent_logvar), _ = self.encoder(data)
        return latent_mu.detach().cpu().numpy(), latent_logvar.detach().cpu().numpy()

    def get_latent_mean(self, data):
        """
        Return the posterior latent mean array for the given input data.

        Parameters
        ----------
        data : torch.Tensor
            Raw input feature tensor.

        Returns
        -------
        numpy.ndarray
            Latent mean array of shape ``(N, latent_dim)`` on CPU.
        """
        return self.get_latent(data)[0]

    def get_latent_names(self):
        return "mu_latent", "logvar_latent"

    def get_metatomic_model(self):
        norm_in = (
            bool(self.normIn.item())
            if isinstance(self.normIn, torch.Tensor)
            else bool(self.normIn)
        )
        model = MetatomicModelVAE(
            encoder=self.encoder_net,
            normIn=norm_in,
            dmean=self.Mean.detach().clone(),
            drange=self.Range.detach().clone(),
            latent_dim=self.latent_dim,
        )
        return model

# ------------------------------------------------------------------
# Symmetric Variational Autoencoder (sVAE)
# ------------------------------------------------------------------

class sVAE(VAE):
    """Symmetric Variational Autoencoder (sVAE).

    Constructs mirrored encoder and decoder layer layouts from the ``network``
    configuration argument by setting ``encoder_network = network`` and
    ``decoder_network = network[:-1][::-1]``.
    """

    _IDENTIFIER = "sVAE"

    def __init__(self,
                 args: Dict[str, Any] = None,
                 **kwargs
                 ):
        args = dict(args) if args is not None else {}
        network = args.pop('network', None)
        if network is not None:
            args['encoder_network'] = network
            args['decoder_network'] = network[:-1][::-1]
        elif 'encoder_network' not in args or 'decoder_network' not in args:
            raise ValueError("Argument 'network' is required for sVAE")
        super().__init__(args=args, **kwargs)

# ------------------------------------------------------------------
# Metatomic Interface
# ------------------------------------------------------------------

try:
    from metatomic.torch import ModelOutput as _MetatomicModelOutput
except ImportError:
    _MetatomicModelOutput = None


class MetatomicModelVAE(torch.nn.Module):
    """Lightweight inference wrapper exposing a VAE encoder for Metatomic.

    Wraps a variational encoder module together with persistent input
    normalization buffers (``normIn``, ``Mean``, and ``Range``) and outputs
    the posterior latent mean tensor.
    """

    def __init__(
        self,
        encoder: torch.nn.Module,
        normIn: bool = False,
        dmean: Optional[torch.Tensor] = None,
        drange: Optional[torch.Tensor] = None,
        latent_dim: Optional[int] = None,
    ):
        """
        Initialize the Metatomic VAE inference wrapper.

        Parameters
        ----------
        encoder : torch.nn.Module
            Variational encoder returning a ``(mean, logvar)`` tuple.
        normIn : bool, optional
            Whether to normalize inputs before encoding, by default ``False``.
        dmean : torch.Tensor, optional
            Feature mean tensor registered as the ``Mean`` buffer. Defaults
            to ``torch.zeros(1)`` when ``None``.
        drange : torch.Tensor, optional
            Feature scale tensor registered as the ``Range`` buffer.
            Defaults to ``torch.ones(1)`` when ``None``.
        latent_dim : int, optional
            Number of collective variables output by this wrapper. When
            ``None``, inferred from ``encoder.layers[-1]`` if available.
        """
        super().__init__()
        self.encoder = encoder
        if latent_dim is not None:
            self.latent_dim: Optional[int] = int(latent_dim)
        elif (
            hasattr(encoder, "layers")
            and isinstance(encoder.layers, (list, tuple))
            and len(encoder.layers) > 0
        ):
            self.latent_dim = int(encoder.layers[-1])
        elif getattr(encoder, "latent_dim", None) is not None:
            self.latent_dim = int(getattr(encoder, "latent_dim"))
        else:
            self.latent_dim = None

        enc_dtype: Optional[torch.dtype] = None
        for param in encoder.parameters():
            if param.is_floating_point():
                enc_dtype = param.dtype
                break

        mean_buf = (
            dmean.detach().clone()
            if isinstance(dmean, torch.Tensor)
            else torch.zeros(1, dtype=enc_dtype or torch.get_default_dtype())
        )
        range_buf = (
            drange.detach().clone()
            if isinstance(drange, torch.Tensor)
            else torch.ones(1, dtype=enc_dtype or torch.get_default_dtype())
        )
        if enc_dtype is not None:
            mean_buf = mean_buf.to(dtype=enc_dtype)
            range_buf = range_buf.to(dtype=enc_dtype)

        norm_flag = (
            bool(normIn.item()) if isinstance(normIn, torch.Tensor) else bool(normIn)
        )
        self.register_buffer("normIn", torch.tensor(norm_flag, dtype=torch.bool))
        self.register_buffer("Mean", mean_buf)
        self.register_buffer("Range", range_buf)

    @torch.jit.unused
    def get_metatomic_outputs(self):
        """
        Return the Metatomic output specification dictionary.

        Returns
        -------
        dict of str to ModelOutput
            Mapping defining the ``"features"`` per-structure output.

        Raises
        ------
        ImportError
            If ``metatomic.torch`` is not installed.
        """
        if _MetatomicModelOutput is None:
            raise ImportError(
                "metatomic.torch is required for get_metatomic_outputs()."
            )
        return {
            "features": _MetatomicModelOutput(quantity="", unit="none", per_atom=False)
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Optionally normalize the input and return the encoded latent mean.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor with batch dimension first (2-D or 3-D+).

        Returns
        -------
        torch.Tensor
            Posterior latent mean tensor produced by ``self.encoder``.
        """
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)
        if x.dtype != self.Mean.dtype:
            x = x.to(dtype=self.Mean.dtype)
        if self.normIn:
            # TorchScript-compatible broadcasting
            mean_expanded = self.Mean.view(1, -1).expand_as(x)
            range_expanded = self.Range.view(1, -1).expand_as(x)
            x = (x - mean_expanded) / range_expanded
        latent = self.encoder(x)
        mean, logvar = latent
        return mean
