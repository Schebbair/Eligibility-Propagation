"""Surrogate gradient functions for spiking neurons.

The true derivative of the Heaviside spike function is a Dirac delta, which
is zero almost everywhere and useless for gradient-based learning. Surrogate
gradients replace it with a smooth approximation that lets error signals flow
through spike events. The function has no effect on the forward pass -- only
on how psi (the local eligibility factor) is computed during e-prop learning.

All surrogate functions here have the same signature:
    psi = fn(voltage, threshold, **kwargs) -> Tensor, shape matches voltage

and return a non-negative value that is largest when voltage ≈ threshold and
decays to 0 as voltage moves away from it.

References:
    Neftci et al. (2019) "Surrogate Gradient Learning in Spiking Neural
    Networks" IEEE Signal Processing Magazine.
    Bellec et al. (2020), Supplementary, for the piecewise-linear form used
    as the default here.
"""

import torch


def piecewise_linear(
    voltage: torch.Tensor,
    threshold: torch.Tensor,
    gamma: float = 0.3,
    beta: float = 1.0,
) -> torch.Tensor:
    """Piecewise-linear (triangular hat) surrogate gradient.

    This is the form used in Bellec et al. (2020):
        psi = (gamma / threshold) * max(0, 1 - beta * |v - theta| / theta)

    It is a triangle centred at v=theta with half-width theta/beta and peak
    value gamma/theta. For a fixed threshold of 1.0 the peak is gamma.

    Args:
        voltage:   Membrane voltage, shape arbitrary.
        threshold: Firing threshold, broadcastable with voltage.
        gamma:     Peak height of the surrogate (default 0.3).
        beta:      Controls the width: smaller beta = wider triangle.

    Returns:
        Surrogate gradient values, same shape as voltage.
    """
    safe_thr = threshold.clamp_min(1e-6)
    return (gamma / safe_thr) * torch.clamp(
        1.0 - beta * torch.abs((voltage - threshold) / safe_thr),
        min=0.0,
    )


def fast_sigmoid(
    voltage: torch.Tensor,
    threshold: torch.Tensor,
    slope: float = 25.0,
) -> torch.Tensor:
    """Fast-sigmoid surrogate gradient.

    Derivative of the sigmoid: psi = slope * sigma(slope*(v-theta))*(1-sigma(...))
    Common in SpyTorch (Zenke & Ganguli, 2021). Smoother than the triangular
    form but has a longer tail.

    Args:
        voltage:   Membrane voltage.
        threshold: Firing threshold, broadcastable with voltage.
        slope:     Steepness; higher = closer to the true Heaviside derivative.

    Returns:
        Surrogate gradient values, same shape as voltage.
    """
    x = slope * (voltage - threshold)
    sig = torch.sigmoid(x)
    return slope * sig * (1.0 - sig)


def super_spike(
    voltage: torch.Tensor,
    threshold: torch.Tensor,
    beta: float = 10.0,
) -> torch.Tensor:
    """SuperSpike surrogate (Zenke & Ganguli 2021): 1/(1+beta*|v-theta|)^2.

    Heavier tails than piecewise-linear, lighter than fast_sigmoid.

    Args:
        voltage:   Membrane voltage.
        threshold: Firing threshold.
        beta:      Steepness (default 10).

    Returns:
        Surrogate gradient values.
    """
    return 1.0 / (1.0 + beta * torch.abs(voltage - threshold)) ** 2


# Registry used by EpropSNN.save()/load() to restore the surrogate by name.
# Surrogates with custom parameters (e.g. functools.partial) are not
# serialisable by name; register them here if you need checkpoints to carry them.
SURROGATES = {
    "piecewise_linear": piecewise_linear,
    "fast_sigmoid": fast_sigmoid,
    "super_spike": super_spike,
}
