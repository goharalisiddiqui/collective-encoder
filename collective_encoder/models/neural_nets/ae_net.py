from typing import Dict, Any

from collective_encoder.models.neural_nets.ae_base import AEBase
from collective_encoder.models.neural_nets.modules.simple_nn import SimpleNN


class AE(AEBase):
    """Standard feed-forward Autoencoder (AE) model.

    Uses :class:`SimpleNN` multilayer perceptrons for both the encoder and
    decoder networks to map dense feature tensors (such as coordinates,
    interatomic distances, or SOAP descriptors) into a low-dimensional latent
    collective-variable space and reconstruct them.
    """

    _IDENTIFIER = "AE"
    _COMPATIBLE_DATASETS = ["DEFAULT", "DISTANCES", "SOAP", "SOAP_PS"]

    def __init__(self,
                args: Dict[str, Any] = None,
                 **kwargs
                ):
        self.save_hyperparameters()
        super().__init__(args=args, **kwargs)

    def init_network(self) -> None:
        self.encoder_net = SimpleNN(layers=self.encoder_network, 
                                    batch_norm=self.batch_norm,
                                    activation=self.activation,
                                    activation_args=self.activation_args)
        self.decoder_net = SimpleNN(layers=self.decoder_network, 
                                    batch_norm=self.batch_norm, 
                                    activation=self.activation,
                                    activation_args=self.activation_args)

    def print_hparams(self):
        super().print_hparams()
        self.log_msg(f"  Network architecture: {self.encoder_network} -> {self.decoder_network}")

# ------------------------------------------------------------------
# Symmetric Autoencoder (sAE) subclass with symmetric encoder and decoder architectures
# ------------------------------------------------------------------

class sAE(AE):
    """Symmetric Autoencoder (sAE) with mirrored encoder and decoder architectures.

    Constructs ``encoder_network`` directly from the required ``network``
    argument and sets ``decoder_network`` to the reversed hidden-layer list
    (``network[:-1][::-1]``).
    """

    _IDENTIFIER = "sAE"

    def __init__(self,
                 args: Dict[str, Any] = None,
                 **kwargs
                 ):
        self.save_hyperparameters()
        args = dict(args) if args is not None else {}
        network = args.pop('network', None)
        if network is not None:
            args['encoder_network'] = network
            args['decoder_network'] = network[:-1][::-1]
        elif 'encoder_network' not in args or 'decoder_network' not in args:
            raise ValueError("Argument 'network' is required for sAE")
        super().__init__(args=args, **kwargs)
