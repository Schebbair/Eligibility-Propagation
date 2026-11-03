"""Top-level EpropSNN model.

A ready-to-use nn.Module: one recurrent LIF/ALIF layer with e-prop gradient
computation and a linear readout. Encoding is NOT part of the model - pass
spike tensors in (see snn_eprop.encoding), so the same model works with
rate-coded images, event cameras, or anything else that yields spikes.

For multi-layer architectures, compose RecurrentSNNLayer directly.

Usage::

    from snn_eprop import EpropSNN, PoissonEncoder
    from snn_eprop.training import eprop_step

    encoder = PoissonEncoder(gain=0.1)
    model   = EpropSNN(input_size=784, hidden_size=256, output_size=10)
    optim   = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    logits, _ = model(encoder(x), labels=y)   # e-prop writes .grad internally
    eprop_step(model, optim)                   # clip + step + zero_grad

    model.save("model.pt")                     # weights AND hyperparameters
    model = EpropSNN.load("model.pt")          # no way to load with wrong tau
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .layers import RecurrentSNNLayer
from .surrogate import SURROGATES, piecewise_linear

_CHECKPOINT_FORMAT = 2


class EpropSNN(nn.Module):
    """Single-layer recurrent SNN trained with e-prop.

    Args:
        input_size:       Dimensionality of the (already-encoded) input.
        hidden_size:      Number of recurrent neurons.
        output_size:      Number of output classes.
        lif_ratio:        Fraction of pure-LIF neurons (1.0 = all LIF,
                          0.0 = all ALIF). Default 0.7.
        tau_mem:          Membrane decay per model step. Default 0.9.
        tau_adapt:        Adaptation decay per model step. Default 0.95.
        tau_readout:      Readout-trace decay per model step. Default 0.9.
        threshold:        Baseline firing threshold. Default 1.0.
        adapt_scale:      Threshold increment per ALIF spike. Default 0.2.
        sparsity:         Fraction of recurrent connections held at zero.
        refractory_steps: Post-spike silence in model steps.
        surrogate_fn:     Surrogate gradient; one of snn_eprop.SURROGATES to
                          be restorable by load(). Default piecewise_linear.
        feedback_type:    "symmetric" (B = W_out^T) or "random".
        feedback_scale:   Std of the random feedback matrix.
        class_weights:    Per-class weights applied to the e-prop error
                          signal (length output_size). Default: all ones.
        readout_steps:    Loss / prediction on the last K steps (None = all).
        filter_traces:    Low-pass filter eligibility traces with
                          tau_readout (exact e-prop). Default True.
        rate_reg:         Firing-rate regularisation coefficient.
        target_rate:      Target spikes per step for the regulariser.
        input_scale:      Init gain of the input weights.
        recurrent_scale:  Init gain of the recurrent weights.

    Note on time constants: tau_* are per *model step*. Their real-time
    meaning depends on how long one step lasts in your data
    (real_tau = -dt / ln(tau)).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        lif_ratio: float = 0.7,
        tau_mem: float = 0.9,
        tau_adapt: float = 0.95,
        tau_readout: float = 0.9,
        threshold: float = 1.0,
        adapt_scale: float = 0.2,
        sparsity: float = 0.8,
        refractory_steps: int = 0,
        surrogate_fn: Optional[Callable] = None,
        feedback_type: str = "symmetric",
        feedback_scale: float = 0.1,
        class_weights: Optional[Sequence[float]] = None,
        readout_steps: Optional[int] = None,
        filter_traces: bool = True,
        rate_reg: float = 0.0,
        target_rate: float = 0.01,
        input_scale: float = 1.0,
        recurrent_scale: float = 1.0,
    ) -> None:
        super().__init__()

        if surrogate_fn is None:
            surrogate_fn = piecewise_linear
        surrogate_name = next((k for k, v in SURROGATES.items() if v is surrogate_fn), None)

        # Everything needed to rebuild an identical model (primitives only, so
        # checkpoints load safely with torch.load(weights_only=True)).
        self._config = dict(
            input_size=input_size, hidden_size=hidden_size, output_size=output_size,
            lif_ratio=lif_ratio, tau_mem=tau_mem, tau_adapt=tau_adapt,
            tau_readout=tau_readout, threshold=threshold, adapt_scale=adapt_scale,
            sparsity=sparsity, refractory_steps=refractory_steps,
            surrogate=surrogate_name, feedback_type=feedback_type,
            feedback_scale=feedback_scale,
            class_weights=None if class_weights is None else [float(w) for w in class_weights],
            readout_steps=readout_steps, filter_traces=filter_traces,
            rate_reg=rate_reg, target_rate=target_rate,
            input_scale=input_scale, recurrent_scale=recurrent_scale,
        )

        self.layer = RecurrentSNNLayer(
            input_size=input_size, hidden_size=hidden_size, output_size=output_size,
            lif_ratio=lif_ratio, tau_mem=tau_mem, tau_adapt=tau_adapt,
            tau_readout=tau_readout, threshold=threshold, adapt_scale=adapt_scale,
            sparsity=sparsity, refractory_steps=refractory_steps,
            surrogate_fn=surrogate_fn, feedback_type=feedback_type,
            feedback_scale=feedback_scale, class_weights=class_weights,
            readout_steps=readout_steps, filter_traces=filter_traces,
            rate_reg=rate_reg, target_rate=target_rate,
            input_scale=input_scale, recurrent_scale=recurrent_scale,
        )

    # ------------------------------------------------------------------
    # Config / checkpointing
    # ------------------------------------------------------------------

    def get_config(self) -> Dict:
        """Constructor arguments needed to rebuild this model."""
        return dict(self._config)

    @classmethod
    def from_config(cls, config: Dict) -> "EpropSNN":
        config = dict(config)
        name = config.pop("surrogate", None)
        if name is None:
            warnings.warn(
                "Checkpoint was saved with a custom surrogate that cannot be restored "
                "by name; falling back to piecewise_linear. This only affects further "
                "e-prop training, not inference.",
                stacklevel=2,
            )
        return cls(surrogate_fn=SURROGATES.get(name), **config)

    def save(self, path) -> None:
        """Save weights together with the hyperparameters that define the dynamics."""
        torch.save(
            {"format_version": _CHECKPOINT_FORMAT,
             "config": self.get_config(),
             "state_dict": self.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path, map_location=None) -> "EpropSNN":
        """Load a model saved with save(). Hyperparameters come from the file."""
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        if ckpt.get("format_version") != _CHECKPOINT_FORMAT:
            raise ValueError(
                f"Unsupported checkpoint format {ckpt.get('format_version')!r} "
                f"(expected {_CHECKPOINT_FORMAT})."
            )
        model = cls.from_config(ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def last_rate(self):
        """Per-neuron spikes/step of the last forward pass."""
        return self.layer.last_rate

    @property
    def last_loss(self):
        """Loss (task + regulariser) of the last e-prop training pass."""
        return self.layer.last_loss

    @property
    def input_size(self) -> int:
        return self.layer.input_size

    @property
    def hidden_size(self) -> int:
        return self.layer.hidden_size

    @property
    def output_size(self) -> int:
        return self.layer.output_size

    def initial_state(self, batch_size: int, device: torch.device) -> Dict:
        """Zeroed state dict, for stateful inference."""
        return self.layer.initial_state(batch_size, device)

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        initial_state: Optional[Dict] = None,
        return_traces: bool = False,
        return_state: bool = False,
    ):
        """One forward pass. See RecurrentSNNLayer.forward for details.

        Returns (logits, traces), or (logits, traces, state) if return_state=True.
        """
        return self.layer(
            x, labels=labels, initial_state=initial_state,
            return_traces=return_traces, return_state=return_state,
        )
