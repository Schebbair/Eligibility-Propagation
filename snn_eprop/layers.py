"""Recurrent spiking layer with e-prop eligibility trace accumulation.

This module contains the core computational unit of the library: a single
recurrent layer of LIF / ALIF neurons whose weights are trained online with
the e-prop learning rule (Bellec et al. 2020, Nature Communications).

Model (per model step t, Bellec et al. 2020 eqs. 6-11)
-------------------------------------------------------
    I_j^t   = sum_i W^in_ji x_i^t + sum_i W^rec_ji z_i^{t-1}
    v_j^t   = alpha (v_j^{t-1} - z_j^{t-1} A_j^{t-1}) + (1 - alpha) I_j^t
    A_j^t   = v_th + beta_j a_j^t
    z_j^t   = H(v_j^t - A_j^t)                  (0 while refractory)
    a_j^t+1 = rho a_j^t + z_j^t
    y_k^t   = kappa y_k^{t-1} + sum_j W^out_kj z_j^t + b_k

The (1 - alpha) input factor only rescales the weights relative to the
paper's formulation; it is included in the eligibility traces below, so the
gradients are exact for the model actually simulated.

E-prop gradient (classification, eqs. 14, 28, 29)
--------------------------------------------------
    eps^v_ji,t   = alpha eps^v_ji,t-1 + (1 - alpha) * pre_i^t
    eps^a_ji,t   = psi_j^{t-1} eps^v_ji,t-1 + (rho - psi_j^{t-1} beta_j) eps^a_ji,t-1
    e_ji^t       = psi_j^t (eps^v_ji,t - beta_j eps^a_ji,t)
    ebar_ji^t    = kappa ebar_ji^{t-1} + e_ji^t           (F_kappa filter)
    L_j^t        = sum_k B_jk (pi_k^t - pi*_k^t)            (learning signal)
    dE/dW_ji     = sum_t L_j^t ebar_ji^t

where pre_i^t is x_i^t for input weights and z_i^{t-1} for recurrent weights.
The derivative of the reset is ignored, as in the paper's main text.
When W^rec = 0 and feedback is symmetric (B = W_out^T), this gradient is
*identical* to BPTT with the same pseudo-derivative; see tests/ and
snn_eprop.bptt for the reference implementation used to check that.

Memory
------
Filtered traces ebar and the ALIF traces eps^a have shape
[batch, hidden, pre] (pre = input_size or hidden_size). They are updated
in place. With filter_traces=False ebar is not stored; the cheaper (but
biased, when kappa > 0) estimator sum_t L_j^t e_ji^t is used instead.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cells import ALIFCell, LIFState, StepOutput
from .surrogate import piecewise_linear


def _contract(w: torch.Tensor, trace: torch.Tensor) -> torch.Tensor:
    """sum_b w[b, h] * trace[b, h, i] -> [h, i].

    Equivalent to einsum("bh,bhi->hi"), but avoids the per-row bmm loop that
    einsum lowers to on CPU (~30% faster for typical sizes).
    """
    return (w.unsqueeze(-1) * trace).sum(0)


def _accumulate_grad(param: torch.Tensor, grad: torch.Tensor) -> None:
    """Add to param.grad following autograd's accumulation semantics."""
    if param.grad is None:
        param.grad = grad.detach().clone()
    else:
        param.grad.add_(grad)


class RecurrentSNNLayer(nn.Module):
    """One recurrent layer of mixed LIF/ALIF neurons trained with e-prop.

    Parameters
    ----------
    input_size, hidden_size, output_size:
        Layer dimensions. The layer owns its linear readout.
    lif_ratio:
        Fraction of neurons that are pure LIF (no adaptation). The rest are
        ALIF. 1.0 = all LIF, 0.0 = all ALIF.
    tau_mem:
        Membrane decay per step (alpha = exp(-dt/tau_m) in Bellec et al.).
    tau_adapt:
        Adaptation decay per step (rho). Only relevant for ALIF neurons.
    tau_readout:
        Readout leak per step (kappa).
    threshold:
        Baseline firing threshold v_th.
    adapt_scale:
        Threshold increment per spike for ALIF neurons (beta).
    sparsity:
        Fraction of recurrent connections held at zero (fixed random mask,
        no self-connections).
    refractory_steps:
        Steps during which a neuron cannot spike after a spike.
    surrogate_fn:
        Pseudo-derivative, (voltage, threshold) -> psi. Default:
        piecewise_linear (gamma=0.3), the form used by Bellec et al.
    feedback_type:
        "symmetric" (B = W_out^T, tracks the readout) or "random" (fixed B).
    feedback_scale:
        Std of the random feedback matrix.
    class_weights:
        Optional per-class weights applied to the error signal.
    readout_steps:
        Number of final time steps on which the loss is applied and over
        which the readout is averaged to produce the returned logits.
        None (default) = all steps.
    filter_traces:
        Low-pass filter the eligibility traces with kappa (exact e-prop,
        default). False = cheaper, biased approximation.
    rate_reg:
        Coefficient c_reg of the firing-rate regulariser
        E_reg = c_reg/2 * sum_j (f_j - target_rate)^2, with f_j the mean
        spike probability of neuron j over batch and time. 0 disables it.
    target_rate:
        Target spikes per step (0.01 = 10 Hz at dt = 1 ms).
    input_scale, recurrent_scale:
        Gains of the default Gaussian initialisation
        W ~ N(0, scale^2 / fan_in).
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

        if not 0.0 <= lif_ratio <= 1.0:
            raise ValueError("lif_ratio must be in [0, 1]")
        if not 0.0 <= sparsity <= 1.0:
            raise ValueError("sparsity must be in [0, 1]")
        if feedback_type not in {"symmetric", "random"}:
            raise ValueError("feedback_type must be 'symmetric' or 'random'")
        if readout_steps is not None and readout_steps < 1:
            raise ValueError("readout_steps must be >= 1 or None")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.tau_mem = tau_mem
        self.tau_adapt = tau_adapt
        self.tau_readout = tau_readout
        self.feedback_type = feedback_type
        self.use_adaptation = lif_ratio < 1.0
        self.readout_steps = readout_steps
        self.filter_traces = filter_traces
        self.rate_reg = rate_reg
        self.target_rate = target_rate

        # ---- Learnable weights -----------------------------------------
        self.input_weights = nn.Linear(input_size, hidden_size, bias=False)
        self.recurrent_weights = nn.Linear(hidden_size, hidden_size, bias=False)
        self.readout_weights = nn.Linear(hidden_size, output_size, bias=True)

        # ---- Fixed buffers ---------------------------------------------
        rec_mask = (torch.rand(hidden_size, hidden_size) >= sparsity).float()
        rec_mask.fill_diagonal_(0.0)
        self.register_buffer("recurrent_mask", rec_mask)

        n_lif = int(round(hidden_size * lif_ratio))
        adaptive_mask = torch.ones(hidden_size)
        adaptive_mask[:n_lif] = 0.0
        self.register_buffer("adaptive_mask", adaptive_mask)
        self.register_buffer("beta_vec", adapt_scale * adaptive_mask)

        self.register_buffer(
            "feedback_weights",
            torch.randn(hidden_size, output_size) * feedback_scale,
        )

        cw = torch.ones(output_size) if class_weights is None else torch.as_tensor(
            class_weights, dtype=torch.float32
        )
        if cw.shape != (output_size,):
            raise ValueError("class_weights must have length output_size")
        self.register_buffer("class_weights", cw)

        self._cell = ALIFCell(
            tau_mem=tau_mem,
            tau_adapt=tau_adapt,
            threshold=threshold,
            adapt_scale=adapt_scale,
            refractory_steps=refractory_steps,
            surrogate_fn=surrogate_fn or piecewise_linear,
        )

        self.reset_parameters(input_scale, recurrent_scale, sparsity)

        # Diagnostics of the last forward pass (not part of the state_dict).
        self.last_rate: Optional[torch.Tensor] = None   # [hidden] spikes/step
        self.last_loss: Optional[float] = None          # task loss (+ reg)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def reset_parameters(self, input_scale: float = 1.0, recurrent_scale: float = 1.0,
                         sparsity: float = 0.0) -> None:
        """Gaussian init W ~ N(0, scale^2 / fan_in) as in Bellec et al.

        The recurrent fan-in counts only the connections kept by the mask.
        """
        h, i = self.hidden_size, self.input_size
        self.input_weights.weight.normal_(0.0, input_scale / math.sqrt(i))
        rec_fan_in = max(1.0, h * (1.0 - sparsity))
        self.recurrent_weights.weight.normal_(0.0, recurrent_scale / math.sqrt(rec_fan_in))
        self.recurrent_weights.weight.mul_(self.recurrent_mask)
        self.readout_weights.weight.normal_(0.0, 1.0 / math.sqrt(h))
        self.readout_weights.bias.zero_()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """Zero-initialised state dict (for stateful inference)."""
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
        """Feedback matrix B [hidden, output] used for the learning signal."""
        if self.feedback_type == "symmetric":
            return self.readout_weights.weight.detach().t()
        return self.feedback_weights

    def masked_recurrent_weight(self) -> torch.Tensor:
        return self.recurrent_weights.weight * self.recurrent_mask

    def readout_window(self, num_steps: int) -> int:
        """First time index of the loss / readout window."""
        k = num_steps if self.readout_steps is None else min(self.readout_steps, num_steps)
        return num_steps - k

    # ------------------------------------------------------------------
    # Forward (simulation + online e-prop accumulation)
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        initial_state: Optional[Dict] = None,
        return_traces: bool = False,
        return_state: bool = False,
    ) -> Union[Tuple[torch.Tensor, Optional[Dict]], Tuple[torch.Tensor, Optional[Dict], Dict]]:
        """Run the layer on a full input sequence.

        Args:
            x: Input sequence [batch, timesteps, input_size] (spikes or
               real-valued currents).
            labels: Class indices [batch]. In training mode, e-prop
               gradients are *accumulated* into ``.grad`` (like autograd).
            initial_state: State from initial_state() or a previous call.
            return_traces: Also return per-step voltage, spikes, adaptation,
               threshold and readout, stacked on dim=1 (on CPU).
            return_state: Also return the final state. Eligibility traces
               are not carried across calls (learning is truncated there).

        Returns:
            (logits, traces) or (logits, traces, state). ``logits`` is the
            readout averaged over the readout window [batch, output_size].
        """
        batch_size, num_steps, _ = x.shape
        device = x.device
        compute_eprop = self.training and labels is not None
        t0 = self.readout_window(num_steps)
        n_window = num_steps - t0

        state = initial_state if initial_state is not None else self.initial_state(batch_size, device)
        lif_state: LIFState = state["lif"]
        readout_trace: torch.Tensor = state["readout_trace"]

        alpha, rho, kappa = self.tau_mem, self.tau_adapt, self.tau_readout
        beta = self.beta_vec                                   # [H]
        w_rec = self.masked_recurrent_weight()
        logits_sum = torch.zeros(batch_size, self.output_size, device=device)
        spike_count = torch.zeros(self.hidden_size, device=device)
        loss_sum = 0.0

        if compute_eprop:
            B, H, I = batch_size, self.hidden_size, self.input_size
            one_hot = F.one_hot(labels, self.output_size).float()
            sample_w = self.class_weights[labels].unsqueeze(1)  # [B, 1]
            fb = self.feedback_matrix()                         # [H, O]

            eps_v_in = torch.zeros(B, I, device=device)
            eps_v_rec = torch.zeros(B, H, device=device)
            if self.use_adaptation:
                eps_a_in = torch.zeros(B, H, I, device=device)
                eps_a_rec = torch.zeros(B, H, H, device=device)
            if self.filter_traces:
                ebar_in = torch.zeros(B, H, I, device=device)
                ebar_rec = torch.zeros(B, H, H, device=device)
            if self.rate_reg > 0:
                ereg_in = torch.zeros(H, I, device=device)
                ereg_rec = torch.zeros(H, H, device=device)
            prev_psi = torch.zeros(B, H, device=device)

            g_in = torch.zeros(H, I, device=device)
            g_rec = torch.zeros(H, H, device=device)
            g_out = torch.zeros(self.output_size, H, device=device)
            g_bias = torch.zeros(self.output_size, device=device)

        if return_traces:
            tr_voltage, tr_spikes, tr_adapt, tr_thresh, tr_logits = [], [], [], [], []

        with torch.no_grad():
            for t in range(num_steps):
                x_t = x[:, t, :]
                z_prev = lif_state.prev_spikes
                current = F.linear(x_t, self.input_weights.weight) + F.linear(z_prev, w_rec)

                out: StepOutput = self._cell(current, lif_state, self.adaptive_mask)
                spike_count += out.spikes.sum(0)

                readout_trace = kappa * readout_trace + out.spikes
                logits = self.readout_weights(readout_trace)
                in_window = t >= t0
                if in_window:
                    logits_sum += logits

                if compute_eprop:
                    psi = out.psi                                   # [B, H]

                    # -- ALIF adaptation eligibility vectors (uses t-1 values)
                    if self.use_adaptation:
                        decay = (rho - prev_psi * beta).unsqueeze(-1)   # [B, H, 1]
                        eps_a_in.mul_(decay).add_(prev_psi.unsqueeze(-1) * eps_v_in.unsqueeze(1))
                        eps_a_rec.mul_(decay).add_(prev_psi.unsqueeze(-1) * eps_v_rec.unsqueeze(1))

                    # -- Membrane eligibility vectors (presynaptic traces)
                    eps_v_in = alpha * eps_v_in + (1.0 - alpha) * x_t
                    eps_v_rec = alpha * eps_v_rec + (1.0 - alpha) * z_prev

                    # -- Learning signal (only inside the loss window)
                    if in_window:
                        probs = torch.softmax(logits, dim=1)
                        err = (probs - one_hot) * sample_w          # [B, O]
                        L = err @ fb.t()                            # [B, H]
                        g_out += err.t() @ readout_trace
                        g_bias += err.sum(0)
                        loss_sum += float(
                            -(sample_w.squeeze(1) * (torch.log(probs + 1e-12) * one_hot).sum(1)).sum()
                        )
                    else:
                        L = None

                    if self.filter_traces:
                        # ebar = kappa * ebar + psi * (eps_v - beta * eps_a)
                        ebar_in.mul_(kappa).add_(psi.unsqueeze(-1) * eps_v_in.unsqueeze(1))
                        ebar_rec.mul_(kappa).add_(psi.unsqueeze(-1) * eps_v_rec.unsqueeze(1))
                        if self.use_adaptation:
                            pb = (psi * beta).unsqueeze(-1)
                            ebar_in.sub_(pb * eps_a_in)
                            ebar_rec.sub_(pb * eps_a_rec)
                        if L is not None:
                            g_in += _contract(L, ebar_in)
                            g_rec += _contract(L, ebar_rec)
                    elif L is not None:
                        wls = L * psi
                        g_in += wls.t() @ eps_v_in
                        g_rec += wls.t() @ eps_v_rec
                        if self.use_adaptation:
                            wb = wls * beta
                            g_in -= _contract(wb, eps_a_in)
                            g_rec -= _contract(wb, eps_a_rec)

                    # -- Unfiltered eligibility sum for the rate regulariser
                    if self.rate_reg > 0:
                        ereg_in += psi.t() @ eps_v_in
                        ereg_rec += psi.t() @ eps_v_rec
                        if self.use_adaptation:
                            pb = psi * beta
                            ereg_in -= _contract(pb, eps_a_in)
                            ereg_rec -= _contract(pb, eps_a_rec)

                    prev_psi = psi

                if return_traces:
                    tr_voltage.append(out.v_pre.cpu())
                    tr_spikes.append(out.spikes.cpu())
                    tr_adapt.append(out.adaptation.cpu())
                    tr_thresh.append(out.threshold.cpu())
                    tr_logits.append(logits.cpu())

                lif_state = LIFState(
                    voltage=out.voltage,
                    adaptation=out.adaptation,
                    refractory=out.refractory,
                    prev_spikes=out.spikes,
                )

        rate = spike_count / (batch_size * num_steps)
        self.last_rate = rate

        if compute_eprop:
            norm = batch_size * n_window
            g_in /= norm
            g_rec /= norm
            g_out /= norm
            g_bias /= norm
            loss = loss_sum / norm
            if self.rate_reg > 0:
                # dE_reg/dz_j^t = c_reg (f_j - f*) / (B T), same for all b, t
                coef = (self.rate_reg * (rate - self.target_rate) / (batch_size * num_steps)).unsqueeze(1)
                g_in += coef * ereg_in
                g_rec += coef * ereg_rec
                loss += 0.5 * self.rate_reg * float(((rate - self.target_rate) ** 2).sum())
            self.last_loss = loss
            _accumulate_grad(self.input_weights.weight, g_in)
            _accumulate_grad(self.recurrent_weights.weight, g_rec * self.recurrent_mask)
            _accumulate_grad(self.readout_weights.weight, g_out)
            _accumulate_grad(self.readout_weights.bias, g_bias)

        traces = None
        if return_traces:
            traces = {
                "voltage": torch.stack(tr_voltage, dim=1),
                "spikes": torch.stack(tr_spikes, dim=1),
                "adaptation": torch.stack(tr_adapt, dim=1),
                "threshold": torch.stack(tr_thresh, dim=1),
                "readout": torch.stack(tr_logits, dim=1),
            }

        logits_out = logits_sum / n_window
        if return_state:
            return logits_out, traces, {"lif": lif_state, "readout_trace": readout_trace}
        return logits_out, traces
