from typing import Dict

import torch

from .kld_uniform_gaussian import CELossKLDUniformGaussian


class CELossKLDGaussianMixture(CELossKLDUniformGaussian):
    """
    KLD loss between a Gaussian encoder and a Gaussian Mixture prior.

    The prior is assumed to be a mixture of `n_components` standard normal
    distributions with equal mixing coefficients.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``n_components`` (int): Number of components in the Gaussian mixture prior.
        Includes all base arguments from `CELossKLDUniformGaussian`.
    kwargs : dict
        Additional keyword arguments.
    """
    _IDENTIFIER = "CELossKLDGaussianMixture"
    _REQUIRED_ARGS = CELossKLDUniformGaussian._REQUIRED_ARGS + ['n_components']

    def kld(self,
            inp: torch.Tensor,
            latent: torch.Tensor,
            output: torch.Tensor,
            labels: torch.Tensor,
            meta: Dict[str, torch.Tensor],
            ) -> torch.Tensor:
        """
        Compute the KLD between the Gaussian latent distribution and a Gaussian Mixture prior.

        The Gaussian Mixture is assumed to have 'n_components' components, each with
        mean 0 and variance 1, and equal mixing coefficients. The KLD is computed
        as the difference between the log-probability of the latent under the Gaussian
        Mixture and the log-probability of the latent under the encoder distribution.

        Mathematical formula:
            KL(q(z|x) || p(z)) = E_{z~q(z|x)}[log q(z|x) - log p(z)]

            where:
            - q(z|x) = N(z; mu, exp(logvar))  [Gaussian encoder]
            - p(z) = (1/n_components) * sum_{k=1}^{n_components} N(z; 0, I)  [Gaussian Mixture prior]
            - log p(z) = logsumexp(...)

        Parameters
        ----------
        inp : torch.Tensor
            Network input (unused).
        latent : torch.Tensor
            Sampled latent variables.
        output : torch.Tensor
            Network output (unused).
        labels : torch.Tensor
            Ground truth labels (unused).
        meta : dict
            Metadata containing ``mu_x`` and ``logvar_x``.

        Returns
        -------
        torch.Tensor
            A 1D tensor of KLD values for each batch sample.
        """
        n_components = int(self.n_components)
        mu = meta[self.mu_name]
        logvar = meta[self.logvar_name]
        z = meta.get("z_sample", latent)
        if z is None:
            z = mu
        device, dtype = z.device, z.dtype
        log_2pi = torch.log(torch.tensor(2.0 * torch.pi, device=device, dtype=dtype))

        # Log-probability under encoder Gaussian q(z|x) = N(mu, exp(logvar)), shape: (B,)
        log_qz_x = -0.5 * torch.sum(
            torch.pow(z - mu, 2) / torch.exp(logvar) + logvar + log_2pi,
            dim=1,
        )

        # Prior component means: distinct equispaced centers along dim 0 when K > 1
        latent_dim = z.shape[1]
        if n_components == 1:
            comp_means = torch.zeros((1, latent_dim), device=device, dtype=dtype)
        else:
            centers = torch.linspace(-1.0, 1.0, n_components, device=device, dtype=dtype)
            comp_means = torch.zeros((n_components, latent_dim), device=device, dtype=dtype)
            comp_means[:, 0] = centers

        # Evaluate log N(z; comp_mean_k, I) for every sample & component: shape (B, K)
        diff = z.unsqueeze(1) - comp_means.unsqueeze(0)  # (B, K, D)
        log_comp = -0.5 * torch.sum(diff.pow(2) + log_2pi, dim=2)  # (B, K)
        log_weights = -torch.log(torch.tensor(float(n_components), device=device, dtype=dtype))
        log_pz = torch.logsumexp(log_comp + log_weights, dim=1)  # (B,)

        kld = log_qz_x - log_pz
        return kld
