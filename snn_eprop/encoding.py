"""Input encoders: convert continuous signals to binary spike trains.

Encoders are separated from the network so that:
  - Users can plug in any encoder (or no encoder for neuromorphic datasets
    that already deliver spikes, such as DVS events).
  - The network core can be tested with deterministic synthetic spikes.
  - Different encoding strategies can be compared without changing the model.

All encoders work on tensors of shape [..., features] and return a spike
tensor of the same shape with values in {0.0, 1.0}.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PoissonEncoder(nn.Module):
    """Rate-coded Poisson encoder.

    Each input value x_i in [0, 1] is treated as a per-step firing probability.
    A spike is drawn independently at each timestep:
        z_i(t) ~ Bernoulli(gain * x_i)

    To use this encoder, pass the same raw frame gain times over frame_hold_steps
    consecutive model steps before advancing to the next frame. The network
    receives gain*frame_hold_steps independent Bernoulli draws per real frame,
    giving a more reliable rate estimate than a single draw.

    Args:
        gain: Scales input values to firing probabilities.
              gain=1.0 means x_i IS the probability (valid for x in [0,1]).
              gain=0.1 (typical for pixel inputs) limits max rate to 10%/step.
    """

    def __init__(self, gain: float = 1.0) -> None:
        super().__init__()
        self.gain = gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a continuous input tensor as a Poisson spike draw.

        Args:
            x: Continuous input, values in [0, 1]. Shape: arbitrary.

        Returns:
            Binary spike tensor, same shape as x.
        """
        prob = (x * self.gain).clamp(0.0, 1.0)
        return torch.bernoulli(prob)


class LatencyEncoder(nn.Module):
    """Rank-order (time-to-first-spike) encoder.

    Stronger inputs produce spikes earlier in the sequence. Over a window of
    T steps, a neuron with input value x_i spikes at step:
        t_spike = round((1 - x_i) * (T - 1))

    Only one spike per neuron per window; neurons with value 0 never spike.

    Args:
        steps: Length of the encoding window in model steps.
    """

    def __init__(self, steps: int) -> None:
        super().__init__()
        self.steps = steps

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Convert one frame into a [steps, *x.shape] binary spike sequence.

        Args:
            x: Input values in [0, 1]. Shape: [batch, features].

        Returns:
            Spike sequence. Shape: [steps, batch, features].
        """
        batch_shape = x.shape
        t_spike = ((1.0 - x) * (self.steps - 1)).round().long()  # [batch, features]
        times = torch.arange(self.steps, device=x.device).view(
            self.steps, *([1] * len(batch_shape))
        )  # [steps, 1, ...]
        spikes = (times == t_spike.unsqueeze(0)).float()  # [steps, batch, features]
        # x == 0 would otherwise map to the last step and spike there.
        return spikes * (x > 0).float().unsqueeze(0)
