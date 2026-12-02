'''
Rational quadratic spline flow implementation adapted from nflows (https://github.com/bayesiains/nflows/blob/v0.14/nflows/transforms/splines/rational_quadratic.py)
Originally based on https://arxiv.org/abs/1906.04032
'''

import torch

def searchsorted(
    bin_locations, 
    inputs, 
    eps=1e-6
):
    """
    Find the bin indices for input values given sorted bin boundaries.

    Adds a small offset ``eps`` in place to the final bin boundary so that
    inputs equal to the upper endpoint are assigned to the last bin.

    Parameters
    ----------
    bin_locations : torch.Tensor
        Sorted bin boundary locations along the last dimension, with shape
        ``(..., num_bins + 1)``. The final boundary is incremented by ``eps``
        in place.
    inputs : torch.Tensor
        Input values to locate within the bins, with shape ``(...)``.
    eps : float, optional
        Small positive offset added to the rightmost bin boundary. Default is
        ``1e-6``.

    Returns
    -------
    torch.Tensor
        Integer tensor of bin indices with the same shape as ``inputs``.
    """
    bin_locations[..., -1] += eps
    
    return torch.sum(inputs[..., None] >= bin_locations, dim=-1) - 1

def nsf_forward(inputs, widths, heights, derivatives, cumwidths, cumheights):
    """
    Apply the forward monotonic rational-quadratic spline transformation.

    Maps inputs within the spline domain to outputs and computes the log
    absolute value of the Jacobian determinant for each element.

    Parameters
    ----------
    inputs : torch.Tensor
        Input values within the spline domain, with shape ``(...)``.
    widths : torch.Tensor
        Bin widths along the input axis, with shape ``(..., num_bins)``.
    heights : torch.Tensor
        Bin heights along the output axis, with shape ``(..., num_bins)``.
    derivatives : torch.Tensor
        Positive knot derivatives at the bin boundaries, with shape
        ``(..., num_bins + 1)``.
    cumwidths : torch.Tensor
        Cumulative bin boundary locations along the input axis, with shape
        ``(..., num_bins + 1)``.
    cumheights : torch.Tensor
        Cumulative bin boundary locations along the output axis, with shape
        ``(..., num_bins + 1)``.

    Returns
    -------
    outputs : torch.Tensor
        Spline-transformed values with the same shape as ``inputs``.
    logabsdet : torch.Tensor
        Log absolute Jacobian determinant of the forward transform, with the
        same shape as ``inputs``.
    """
    bin_idx = searchsorted(cumwidths, inputs)[..., None]
    
    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]
    
    theta = (inputs - input_cumwidths) / input_bin_widths
    theta_one_minus_theta = theta * (1 - theta)

    numerator = input_heights * (
        input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
    )
    denominator = input_delta + (
        (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
        * theta_one_minus_theta
    )
    outputs = input_cumheights + numerator / denominator

    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * theta.pow(2)
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - theta).pow(2)
    )
    logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

    return outputs, logabsdet

def nsf_inverse(inputs, widths, heights, derivatives, cumwidths, cumheights):
    """
    Apply the inverse monotonic rational-quadratic spline transformation.

    Inverts the rational-quadratic spline by solving the per-bin quadratic
    equation and computes the log absolute Jacobian determinant of the inverse
    transform.

    Parameters
    ----------
    inputs : torch.Tensor
        Input values within the spline codomain, with shape ``(...)``.
    widths : torch.Tensor
        Bin widths along the domain axis, with shape ``(..., num_bins)``.
    heights : torch.Tensor
        Bin heights along the codomain axis, with shape ``(..., num_bins)``.
    derivatives : torch.Tensor
        Positive knot derivatives at the bin boundaries, with shape
        ``(..., num_bins + 1)``.
    cumwidths : torch.Tensor
        Cumulative bin boundary locations along the domain axis, with shape
        ``(..., num_bins + 1)``.
    cumheights : torch.Tensor
        Cumulative bin boundary locations along the codomain axis, with shape
        ``(..., num_bins + 1)``.

    Returns
    -------
    outputs : torch.Tensor
        Inverse-transformed values with the same shape as ``inputs``.
    logabsdet : torch.Tensor
        Log absolute Jacobian determinant of the inverse transform (negative of
        the forward log derivative), with the same shape as ``inputs``.

    Raises
    ------
    AssertionError
        If the quadratic discriminant is negative for any element.
    """
    bin_idx = searchsorted(cumheights, inputs)[..., None]
    
    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    input_heights = heights.gather(-1, bin_idx)[..., 0]
    
    a = (inputs - input_cumheights) * (
        input_derivatives + input_derivatives_plus_one - 2 * input_delta
    ) + input_heights * (input_delta - input_derivatives)
    b = input_heights * input_derivatives - (inputs - input_cumheights) * (
        input_derivatives + input_derivatives_plus_one - 2 * input_delta
    )
    c = -input_delta * (inputs - input_cumheights)

    discriminant = b.pow(2) - 4 * a * c
    assert (discriminant >= 0).all()

    root = (2 * c) / (-b - torch.sqrt(discriminant))
    # root = (- b + torch.sqrt(discriminant)) / (2 * a)
    outputs = root * input_bin_widths + input_cumwidths

    theta_one_minus_theta = root * (1 - root)
    denominator = input_delta + (
        (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
        * theta_one_minus_theta
    )
    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * root.pow(2)
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - root).pow(2)
    )
    logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

    return outputs, -logabsdet
    