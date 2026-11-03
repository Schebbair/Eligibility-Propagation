"""snn_eprop — Spiking Neural Networks with Eligibility Propagation in PyTorch.

A minimal, well-documented library for building and training recurrent SNNs
using the e-prop learning rule (Bellec et al. 2020, Nature Communications).

Quick start::

    import torch
    from snn_eprop import EpropSNN, PoissonEncoder

    from snn_eprop.training import eprop_step

    encoder = PoissonEncoder()
    model   = EpropSNN(input_size=28, hidden_size=128, output_size=10)
    optim   = torch.optim.Adam(model.parameters(), lr=1e-3)

    # One training step
    model.train()
    x_spikes = encoder(x_batch)              # [B, T, 28]
    logits, _ = model(x_spikes, labels=y)    # e-prop accumulates .grad online
    eprop_step(model, optim)                 # clip + step + zero_grad

Public API
----------
EpropSNN          — Ready-to-use single-layer model.
RecurrentSNNLayer — Lower-level building block for multi-layer setups.
PoissonEncoder    — Rate-coded Poisson spike encoder.
LatencyEncoder    — Rank-order (time-to-first-spike) encoder.
LIFState          — State dataclass (voltage, adaptation, refractory, spikes).
piecewise_linear  — Default surrogate gradient (Bellec 2020 form).
fast_sigmoid      — Sigmoid-derivative surrogate (Zenke & Ganguli 2021).
super_spike       — SuperSpike surrogate.
bptt_backward     — Exact BPTT gradients for the same model (baseline).
gradient_alignment— Cosine similarity of e-prop vs BPTT gradients.

Reference
---------
Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R.,
& Maass, W. (2020). A solution to the learning dilemma for recurrent networks
of spiking neurons. Nature Communications, 11, 3625.
"""

from .network import EpropSNN
from .layers import RecurrentSNNLayer
from .cells import LIFState, LIFCell, ALIFCell, StepOutput
from .encoding import PoissonEncoder, LatencyEncoder
from .surrogate import piecewise_linear, fast_sigmoid, super_spike, SURROGATES
from .bptt import bptt_backward, bptt_loss, compare_gradients, gradient_alignment

__version__ = "0.2.0"
__author__  = "Mateo Jure Vaquero"
__license__ = "MIT"

__all__ = [
    # Top-level model
    "EpropSNN",
    # Lower-level building blocks
    "RecurrentSNNLayer",
    "LIFCell",
    "ALIFCell",
    "LIFState",
    "StepOutput",
    # Encoders
    "PoissonEncoder",
    "LatencyEncoder",
    # Surrogate gradients
    "piecewise_linear",
    "fast_sigmoid",
    "super_spike",
    "SURROGATES",
    # BPTT reference (baselines / verification)
    "bptt_backward",
    "bptt_loss",
    "compare_gradients",
    "gradient_alignment",
]
