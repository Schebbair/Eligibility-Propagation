"""Recurrent spiking layer with e-prop eligibility trace accumulation.

This module contains the core computational unit of the library: a single
recurrent layer of spiking neurons whose weights can be trained with the
e-prop learning rule (Bellec et al. 2020).

Memory-efficiency notes
-----------------------
The ALIF adaptation eligibility trace elig_a has shape
[batch, hidden, input] — the largest tensor in the system (~3 GB for
typical pedestrian-task settings). Two optimisations are applied:

1. In-place updates: the two-line update
       elig_a_in *= decay_term
       elig_a_in += outer(prev_psi, elig_v_in)
   avoids allocating a second [batch, hidden, input] tensor on every step.
   This is safe because we are inside torch.no_grad() and elig_a_in has no
   other consumers at the point of update.

2. No combined_in intermediate: instead of materialising
       combined = elig_v_in.unsqueeze(1) - beta * elig_a_in
   and then contracting it, the contribution to grad_in is split into two
   separate einsums:
       term_v = einsum("bh,bi->hi", wls, elig_v_in)
       term_a = einsum("bh,bhi->hi", wls * beta, elig_a_in)
   Both contractions are smaller; the [batch, hidden, input] intermediate
   never exists.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cells import ALIFCell, LIFState, StepOutput
from .surrogate import piecewise_linear


class RecurrentSNNLayer(nn.Module):
    """One recurrent layer of mixed LIF/ALIF neurons trained with e-prop.

    Parameters
    ----------
    input_size:
        Dimensionality of the input at each timestep (after encoding).
    hidden_size:
        Number of neurons in this layer.
    lif_ratio:
        Fraction of neurons that are pure LIF (no adaptation). The remaining
        fraction are ALIF. Set to 1.0 for all-LIF, 0.0 for all-ALIF.
    tau_mem:
        Membrane decay constant (rho_m in Bellec et al.).
    tau_adapt:
        Adaptation decay constant (rho_a). Only relevant for ALIF neurons.
    tau_readout:
        Decay constant for the low-pass readout trace.
    threshold:
        Baseline firing threshold.
    adapt_scale:
        Per-spike threshold increment for ALIF neurons (beta in Bellec et al.).
    sparsity:
        Fraction of recurrent connections initialised and kept at zero.
        A random binary mask is created at construction and never changes.
        The diagonal is always zero (no self-connections).
    refractory_steps:
        Number of timesteps a neuron is silenced after firing.
    surrogate_fn:
        Pluggable surrogate gradient callable with signature
        (voltage, threshold) -> psi. Defaults to piecewise_linear.
    feedback_type:
        "symmetric"  — e-prop feedback matrix B = W_out^T (updated each
                       forward pass to track the current readout weights).
        "random"     — B is a fixed random matrix drawn at construction.
    feedback_scale:
        Std-dev of the random feedback matrix when feedback_type="random".
    output_size:
        Number of output neurons. Required to size the feedback matrix and
        the readout weight matrix.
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
    ) -> None:
        super().__init__()

        assert 0.0 <= lif_ratio <= 1.0
        assert feedback_type in {"symmetric", "random"}

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.tau_mem = tau_mem
        self.tau_adapt = tau_adapt
        self.tau_readout = tau_readout
        self.feedback_type = feedback_type
        self.use_adaptation = lif_ratio < 1.0

        # ------------------------------------------------------------------
        # Learnable weights
        # ------------------------------------------------------------------
        self.input_weights = nn.Linear(input_size, hidden_size, bias=False)
        self.recurrent_weights = nn.Linear(hidden_size, hidden_size, bias=False)
        self.readout_weights = nn.Linear(hidden_size, output_size, bias=False)

        # ------------------------------------------------------------------
        # Fixed buffers (not trained, but saved with the model)
        # ------------------------------------------------------------------

        # Recurrent sparsity mask: 1 where connections are active
        rec_mask = (torch.rand(hidden_size, hidden_size) > sparsity).float()
        rec_mask.fill_diagonal_(0.0)          # no self-connections
        self.register_buffer("recurrent_mask", rec_mask)

        # Per-neuron adaptation mask: 0 for LIF, 1 for ALIF
        n_lif = int(round(hidden_size * lif_ratio))
        adaptive_mask = torch.ones(hidden_size)
        adaptive_mask[:n_lif] = 0.0
        self.register_buffer("adaptive_mask", adaptive_mask)

        # Beta vector: adapt_scale for ALIF neurons, 0 for LIF
        self.register_buffer("beta_vec", adapt_scale * adaptive_mask)

        # Random feedback matrix (used only when feedback_type="random")
        self.register_buffer(
            "feedback_weights",
            torch.randn(hidden_size, output_size) * feedback_scale,
        )

        # Per-class weight applied to the e-prop error signal. A weighted
        # nn.CrossEntropyLoss does NOT help here: e-prop never calls
        # loss.backward(), so the weight must enter the learning signal itself.
        cw = torch.ones(output_size) if class_weights is None else torch.as_tensor(
            class_weights, dtype=torch.float32
        )
        assert cw.shape == (output_size,), "class_weights must have length output_size"
        self.register_buffer("class_weights", cw)

        # ------------------------------------------------------------------
        # Neuron cell (ALIF handles both LIF and ALIF via adaptive_mask)
        # ------------------------------------------------------------------
        self._cell = ALIFCell(
            tau_mem=tau_mem,
            tau_adapt=tau_adapt,
            threshold=threshold,
            adapt_scale=adapt_scale,
            refractory_steps=refractory_steps,
            surrogate_fn=surrogate_fn or piecewise_linear,
        )

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Return a dict of zero-initialised state tensors.

        This is provided as a convenience; users can also supply their own
        initial states for stateful (non-resetting) inference.
        """
        z = torch.zeros(batch_size, self.hidden_size, device=device)
        return {
            "lif": LIFState(
                voltage=z.clone(),
                adaptation=z.clone(),
                refractory=z.clone(),
                prev_spikes=z.clone(),
            ),
            "readout_trace": z.clone(),
        }

    def feedback_matrix(self) -> torch.Tensor:
        """Return the current feedback matrix B used in the e-prop learning signal.

        For symmetric feedback, B = W_out^T and is recomputed each call so
        that it tracks the current readout weights. For random feedback, a
        fixed matrix drawn at construction is returned.
        """
        if self.feedback_type == "symmetric":
            return self.readout_weights.weight.detach().t()   # [hidden, output]
        return self.feedback_weights                           # [hidden, output]

    # ------------------------------------------------------------------
    # Core forward (runs the timestep loop and optionally accumulates e-prop)
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        initial_state: Optional[Dict] = None,
        return_traces: bool = False,
        return_state: bool = False,
    ) -> Union[Tuple[torch.Tensor, Optional[Dict]], Tuple[torch.Tensor, Optional[Dict], Dict]]:
        """Run the layer on a full spike sequence.

        Args:
            x:
                Input spike sequence. Shape: [batch, timesteps, input_size].
                Should already be encoded (0/1 values).
            labels:
                Ground-truth class indices. Shape: [batch]. When supplied and
                the layer is in training mode, e-prop gradients are computed
                and written to weight.grad. When None or in eval mode, the
                forward pass is purely inferential.
            initial_state:
                Optional dict returned by initial_state() or carried over from
                a previous call for stateful inference. If None, zeros are used.
            return_traces:
                If True, return a dict of per-timestep tensors (voltage,
                spikes, adaptation, threshold, readout logits) stacked along
                dim=1. Useful for visualisation and debugging. Slightly slower
                due to the .append() overhead.

            return_state:
                If True, also return the final state dict (same structure as
                initial_state()). Passing it as initial_state to the next call
                continues the dynamics instead of restarting from zero.
                Eligibility traces are NOT carried over: each call starts a
                fresh e-prop trace, i.e. learning is truncated at call
                boundaries even when the neuron state continues.

        Returns:
            (logits, traces)            when return_state=False (default)
            (logits, traces, state)     when return_state=True
            logits: Final-step readout logits. Shape: [batch, output_size].
            traces: Dict of stacked tensors if return_traces=True, else None.
        """
        batch_size, num_steps, _ = x.shape
        device = x.device
        compute_eprop = self.training and labels is not None

        # ---- State -------------------------------------------------------
        state = initial_state if initial_state is not None else self.initial_state(batch_size, device)
        lif_state: LIFState = state["lif"]
        readout_trace: torch.Tensor = state["readout_trace"]

        # ---- E-prop accumulators (only allocated when training) ----------
        if compute_eprop:
            one_hot = torch.zeros(batch_size, self.output_size, device=device)
            one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
            B = self.feedback_matrix()           # [hidden, output]

            elig_v_in  = torch.zeros(batch_size, self.input_size,   device=device)
            elig_v_rec = torch.zeros(batch_size, self.hidden_size,  device=device)

            if self.use_adaptation:
                # Largest tensors — [batch, hidden, input/hidden]
                elig_a_in  = torch.zeros(batch_size, self.hidden_size, self.input_size,  device=device)
                elig_a_rec = torch.zeros(batch_size, self.hidden_size, self.hidden_size, device=device)

            prev_psi = torch.zeros(batch_size, self.hidden_size, device=device)

            grad_in_accum  = torch.zeros(self.hidden_size, self.input_size,  device=device)
            grad_rec_accum = torch.zeros(self.hidden_size, self.hidden_size, device=device)
            grad_out_accum = torch.zeros(self.output_size, self.hidden_size, device=device)

        # ---- Optional trace buffers -------------------------------------
        if return_traces:
            tr_voltage, tr_spikes, tr_adapt, tr_thresh, tr_logits = [], [], [], [], []

        # ---- Timestep loop ----------------------------------------------
        with torch.no_grad():
            for t in range(num_steps):
                x_t = x[:, t, :]   # [batch, input_size]

                # Recurrent current (masked weights preserve sparsity)
                masked_rec = self.recurrent_weights.weight * self.recurrent_mask
                current = (
                    self.input_weights(x_t)
                    + F.linear(lif_state.prev_spikes, masked_rec)
                )

                # Neuron step
                out: StepOutput = self._cell(current, lif_state, self.adaptive_mask)

                # Readout trace and logits
                readout_trace = self.tau_readout * readout_trace + out.spikes
                logits = self.readout_weights(readout_trace)

                # ----------------------------------------------------------
                # E-prop gradient accumulation
                # ----------------------------------------------------------
                if compute_eprop:
                    probs   = torch.softmax(logits, dim=1)
                    sample_w = self.class_weights[labels].unsqueeze(1)   # [batch, 1]
                    error_t = (probs - one_hot) * sample_w  # [batch, output]
                    ls_t    = error_t @ B.t()              # [batch, hidden] — learning signal

                    wls = ls_t * out.psi                   # [batch, hidden] — weighted by psi

                    if self.use_adaptation:
                        # ---- Adaptation eligibility update (IN-PLACE) ----
                        # decay_term: [batch, hidden, 1]
                        decay_term = (
                            self.tau_adapt - prev_psi * self.beta_vec.unsqueeze(0)
                        ).unsqueeze(-1)
                        # elig_a_in update: in-place to avoid 3 GB intermediate
                        elig_a_in  *= decay_term
                        elig_a_in  += prev_psi.unsqueeze(-1) * elig_v_in.unsqueeze(1)
                        elig_a_rec *= decay_term
                        elig_a_rec += prev_psi.unsqueeze(-1) * elig_v_rec.unsqueeze(1)

                    # ---- Membrane eligibility update ---------------------
                    elig_v_in  = self.tau_mem * elig_v_in  + x_t
                    elig_v_rec = self.tau_mem * elig_v_rec + lif_state.prev_spikes

                    # ---- Gradient accumulation (no combined_in intermediate) ---
                    if self.use_adaptation:
                        # Split the computation to avoid materialising
                        # combined = elig_v.unsqueeze(1) - beta * elig_a
                        # which would be another [batch, hidden, input] tensor.
                        beta = self.beta_vec.unsqueeze(0)       # [1, hidden]
                        grad_in_accum += (
                            torch.einsum("bh,bi->hi", wls, elig_v_in)
                            - torch.einsum("bh,bhi->hi", wls * beta, elig_a_in)
                        )
                        grad_rec_accum += (
                            torch.einsum("bh,bi->hi", wls, elig_v_rec)
                            - torch.einsum("bh,bhi->hi", wls * beta, elig_a_rec)
                        )
                    else:
                        # Pure LIF: no adaptation term at all
                        grad_in_accum  += torch.einsum("bh,bi->hi", wls, elig_v_in)
                        grad_rec_accum += torch.einsum("bh,bi->hi", wls, elig_v_rec)

                    grad_out_accum += torch.einsum("bo,bh->oh", error_t, readout_trace)
                    prev_psi = out.psi

                # ----------------------------------------------------------
                # Optional trace collection
                # ----------------------------------------------------------
                if return_traces:
                    tr_voltage.append(out.v_pre.detach().cpu())
                    tr_spikes.append(out.spikes.detach().cpu())
                    tr_adapt.append(out.adaptation.detach().cpu())
                    tr_thresh.append(out.threshold.detach().cpu())
                    tr_logits.append(logits.detach().cpu())

                # Update state for next step
                lif_state = LIFState(
                    voltage=out.voltage,
                    adaptation=out.adaptation,
                    refractory=out.refractory,
                    prev_spikes=out.spikes,
                )

        # ---- Write e-prop gradients to .grad attributes -----------------
        if compute_eprop:
            norm = batch_size * num_steps
            self.input_weights.weight.grad = grad_in_accum / norm
            self.recurrent_weights.weight.grad = (
                (grad_rec_accum / norm) * self.recurrent_mask   # enforce sparsity
            )
            self.readout_weights.weight.grad = grad_out_accum / norm

        # ---- Assemble traces if requested --------------------------------
        traces = None
        if return_traces:
            traces = {
                "voltage":      torch.stack(tr_voltage, dim=1),   # [batch, T, hidden]
                "spikes":       torch.stack(tr_spikes,  dim=1),
                "adaptation":   torch.stack(tr_adapt,   dim=1),
                "threshold":    torch.stack(tr_thresh,  dim=1),
                "readout":      torch.stack(tr_logits,  dim=1),   # [batch, T, output]
            }

        if return_state:
            final_state = {"lif": lif_state, "readout_trace": readout_trace}
            return logits, traces, final_state
        return logits, traces
