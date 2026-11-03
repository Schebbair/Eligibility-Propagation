"""Single-step neuron dynamics for LIF and ALIF neurons.

Each cell takes one timestep of input current and the previous state,
and returns the new state plus the quantities needed for e-prop.
Cells have no learnable parameters — weights live in the layer above.

Design note: cells are pure functions wrapped in nn.Module only for
device/dtype consistency via register_buffer. All tensors are created
externally; cells never allocate hidden state themselves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn

from .surrogate import piecewise_linear


@dataclass
class LIFState:
    """All state variables for one LIF (or ALIF) hidden layer.

    Attributes:
        voltage:      Membrane potential.          Shape: [batch, hidden]
        adaptation:   Adaptation/fatigue counter.  Shape: [batch, hidden]
                      Always zero for pure LIF neurons (adaptive_mask=0).
        refractory:   Refractory countdown.        Shape: [batch, hidden]
        prev_spikes:  Spikes at t-1 (recurrent input for t). Shape: [batch, hidden]
    """

    voltage: torch.Tensor
    adaptation: torch.Tensor
    refractory: torch.Tensor
    prev_spikes: torch.Tensor

    @classmethod
    def zeros(cls, batch: int, hidden: int, device: torch.device, dtype: torch.dtype = torch.float32) -> "LIFState":
        z = torch.zeros(batch, hidden, device=device, dtype=dtype)
        return cls(voltage=z.clone(), adaptation=z.clone(), refractory=z.clone(), prev_spikes=z.clone())


@dataclass
class StepOutput:
    """Everything produced by one neuron step that the layer/network needs.

    Attributes:
        spikes:     Binary spike tensor.     Shape: [batch, hidden]
        voltage:    Post-reset voltage.      Shape: [batch, hidden]
        adaptation: Updated adaptation.      Shape: [batch, hidden]
        refractory: Updated refractory.      Shape: [batch, hidden]
        psi:        Surrogate gradient.      Shape: [batch, hidden]
        threshold:  Effective threshold.     Shape: [batch, hidden]
        v_pre:      Voltage before reset (for visualisation). Shape: [batch, hidden]
    """

    spikes: torch.Tensor
    voltage: torch.Tensor
    adaptation: torch.Tensor
    refractory: torch.Tensor
    psi: torch.Tensor
    threshold: torch.Tensor
    v_pre: torch.Tensor


class LIFCell(nn.Module):
    """Leaky Integrate-and-Fire neuron step.

    Implements:
        v(t) = tau_mem * v(t-1) + (1 - tau_mem) * I(t)     [pre-reset]
        z(t) = Heaviside(v(t) - theta)   (0 while refractory)
        v(t) = v(t) - z(t) * theta                          [soft reset]

    The (1 - tau_mem) factor on the current ensures that at steady state with
    constant input I, the membrane voltage converges to I, not I/(1-tau_mem).
    This is the correct normalised LIF formulation.

    No adaptation is tracked; this cell is used for the LIF sub-population in
    a mixed LIF/ALIF layer. For the ALIF variant, use ALIFCell.

    Args:
        tau_mem:          Membrane decay constant (rho in Bellec et al.).
        threshold:        Firing threshold.
        refractory_steps: Number of steps a neuron is silenced after firing.
        surrogate_fn:     Callable with signature (voltage, threshold) -> psi.
                          Defaults to piecewise_linear.
    """

    def __init__(
        self,
        tau_mem: float = 0.9,
        threshold: float = 1.0,
        refractory_steps: int = 0,
        surrogate_fn: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.tau_mem = tau_mem
        self.threshold = threshold
        self.refractory_steps = refractory_steps
        self.surrogate_fn = surrogate_fn or piecewise_linear

    def forward(self, current: torch.Tensor, state: LIFState) -> StepOutput:
        """One timestep forward.

        Args:
            current: Input current at this step. Shape: [batch, hidden]
            state:   Previous LIFState.

        Returns:
            StepOutput with all updated quantities.
        """
        # Effective threshold (fixed for LIF, but kept as a tensor for
        # interface compatibility with ALIFCell)
        thr = torch.full_like(state.voltage, self.threshold)

        # Membrane integration with correct normalisation
        voltage = self.tau_mem * state.voltage + (1.0 - self.tau_mem) * current

        # Refractoriness (Bellec et al. 2020): the spike output z is clamped
        # to 0 during the refractory period and the pseudo-derivative is 0;
        # the membrane keeps integrating.
        available = state.refractory <= 0
        v_pre = voltage  # capture before reset (alias — voltage is rebound below)

        # Surrogate gradient (evaluated at pre-reset voltage)
        psi = self.surrogate_fn(voltage, thr) * available.float()

        # Spike
        spikes = ((voltage > thr) & available).float()

        # Soft reset: subtract threshold from voltage on spike
        voltage = voltage - spikes * thr

        # Refractory update
        refractory = torch.clamp(state.refractory - 1, min=0)
        if self.refractory_steps > 0:
            refractory = torch.where(
                spikes > 0,
                torch.full_like(refractory, float(self.refractory_steps)),
                refractory,
            )

        return StepOutput(
            spikes=spikes,
            voltage=voltage,
            adaptation=state.adaptation,  # unchanged in pure LIF
            refractory=refractory,
            psi=psi,
            threshold=thr,
            v_pre=v_pre,
        )


class ALIFCell(nn.Module):
    """Adaptive Leaky Integrate-and-Fire neuron step.

    Extends LIFCell with spike-frequency adaptation: each spike raises the
    effective threshold by adapt_scale, which decays back to baseline with
    time constant tau_adapt.

        theta(t) = threshold + adapt_scale * a(t)
        a(t)     = tau_adapt * a(t-1) + z(t)

    Neurons in the LIF sub-population of a mixed layer are handled by keeping
    adaptive_mask=0 for those neurons, so they never accumulate adaptation.
    Rather than having two separate cells, the layer passes an adaptive_mask
    buffer that zeros out adaptation updates for LIF neurons.

    Args:
        tau_mem:          Membrane decay constant.
        tau_adapt:        Adaptation decay constant.
        threshold:        Baseline firing threshold.
        adapt_scale:      How much each spike raises the threshold.
        refractory_steps: Post-spike refractory period in model steps.
        surrogate_fn:     Pluggable surrogate gradient.
    """

    def __init__(
        self,
        tau_mem: float = 0.9,
        tau_adapt: float = 0.95,
        threshold: float = 1.0,
        adapt_scale: float = 0.2,
        refractory_steps: int = 0,
        surrogate_fn: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.tau_mem = tau_mem
        self.tau_adapt = tau_adapt
        self.threshold = threshold
        self.adapt_scale = adapt_scale
        self.refractory_steps = refractory_steps
        self.surrogate_fn = surrogate_fn or piecewise_linear

    def forward(
        self,
        current: torch.Tensor,
        state: LIFState,
        adaptive_mask: torch.Tensor,  # [hidden] — 0 for LIF, 1 for ALIF neurons
    ) -> StepOutput:
        """One timestep forward.

        Args:
            current:       Input current. Shape: [batch, hidden]
            state:         Previous LIFState.
            adaptive_mask: Per-neuron binary mask. Shape: [hidden]
                           Neurons with mask=0 behave as plain LIF.

        Returns:
            StepOutput with all updated quantities.
        """
        # Effective (adaptive) threshold — varies per ALIF neuron
        thr = self.threshold + self.adapt_scale * state.adaptation * adaptive_mask

        # Membrane integration
        voltage = self.tau_mem * state.voltage + (1.0 - self.tau_mem) * current

        # Refractoriness: clamp z and psi, keep integrating v (Bellec et al. 2020)
        available = state.refractory <= 0
        v_pre = voltage

        # Pseudo-derivative, Bellec et al. (2020), Methods:
        #   psi = gamma / v_th * max(0, 1 - |v - A| / v_th)
        # i.e. centred on the adaptive threshold A but *normalised by the
        # baseline* v_th. Evaluating surrogate_fn(v - (A - v_th), v_th) gives
        # exactly that for every surrogate (all depend on v - threshold).
        base_thr = torch.full_like(voltage, self.threshold)
        psi = self.surrogate_fn(voltage - (thr - base_thr), base_thr) * available.float()

        # Spike
        spikes = ((voltage > thr) & available).float()

        # Soft reset
        voltage = voltage - spikes * thr

        # Adaptation update (LIF neurons: adaptive_mask=0, so no change)
        adaptation = self.tau_adapt * state.adaptation + spikes * adaptive_mask

        # Refractory
        refractory = torch.clamp(state.refractory - 1, min=0)
        if self.refractory_steps > 0:
            refractory = torch.where(
                spikes > 0,
                torch.full_like(refractory, float(self.refractory_steps)),
                refractory,
            )

        return StepOutput(
            spikes=spikes,
            voltage=voltage,
            adaptation=adaptation,
            refractory=refractory,
            psi=psi,
            threshold=thr,
            v_pre=v_pre,
        )
