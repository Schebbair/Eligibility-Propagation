"""Reference BPTT implementation for the exact same model.

E-prop is an *approximation* of the gradient computed by backpropagation
through time (BPTT). To make that comparison concrete, this module re-runs
the dynamics of a RecurrentSNNLayer / EpropSNN with PyTorch autograd, using
the same weights, the same pseudo-derivative and the same loss, and lets
autograd compute the full gradient.

Uses:
  * Baseline: train the same network with BPTT for benchmarks.
  * Verification: with W_rec = 0 and symmetric feedback, e-prop must match
    BPTT to numerical precision (Bellec et al. 2020); tests check this.
  * Analysis: measure the cosine similarity between e-prop and BPTT
    gradients during training (see gradient_alignment()).

Conventions shared with the e-prop implementation:
  * Spikes use the pseudo-derivative psi as dz/dv (and -psi as dz/dA).
  * The reset term z^{t-1} A^{t-1} is detached (as in the paper).
  * Refractoriness clamps z (and therefore its gradient) to 0.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RecurrentSNNLayer


def _as_layer(model: nn.Module) -> RecurrentSNNLayer:
    if isinstance(model, RecurrentSNNLayer):
        return model
    layer = getattr(model, "layer", None)
    if isinstance(layer, RecurrentSNNLayer):
        return layer
    raise TypeError("Expected a RecurrentSNNLayer or a model with a .layer attribute")


def bptt_loss(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable simulation; returns (loss, logits).

    The loss is identical to the one e-prop descends:
        sum_{t in window} sum_b w_b CE(y_b^t, label_b) / (B * K)
        + rate_reg/2 * sum_j (f_j - target_rate)^2
    """
    layer = _as_layer(model)
    cell = layer._cell
    B, T, _ = x.shape
    device = x.device
    t0 = layer.readout_window(T)
    K = T - t0

    alpha, rho, kappa = layer.tau_mem, layer.tau_adapt, layer.tau_readout
    v_th = cell.threshold
    beta = layer.beta_vec
    mask = layer.adaptive_mask
    w_in = layer.input_weights.weight
    w_rec = layer.masked_recurrent_weight()
    sample_w = layer.class_weights[labels]

    H = layer.hidden_size
    v = torch.zeros(B, H, device=device)
    a = torch.zeros(B, H, device=device)
    z = torch.zeros(B, H, device=device)
    reset = torch.zeros(B, H, device=device)
    refr = torch.zeros(B, H, device=device)
    ytrace = torch.zeros(B, H, device=device)

    task_loss = x.new_zeros(())
    logits_sum = x.new_zeros(B, layer.output_size)
    spikes = []

    for t in range(T):
        current = F.linear(x[:, t], w_in) + F.linear(z, w_rec)
        v = alpha * (v - reset) + (1.0 - alpha) * current   # same order as ALIFCell
        A = v_th + beta * a
        u = v - A
        available = (refr <= 0).float()
        psi = cell.surrogate_fn(u + v_th, torch.full_like(u, v_th)).detach() * available
        z_val = ((u > 0).float() * available).detach()
        # Straight-through with the pseudo-derivative: forward = z_val,
        # dz/du = psi.
        z = z_val + psi * (u - u.detach())

        reset = (z * A).detach()
        a = rho * a + z * mask
        refr = torch.clamp(refr - 1, min=0)
        if cell.refractory_steps > 0:
            refr = torch.where(z_val > 0, torch.full_like(refr, float(cell.refractory_steps)), refr)

        ytrace = kappa * ytrace + z
        y = layer.readout_weights(ytrace)
        spikes.append(z)
        if t >= t0:
            logits_sum = logits_sum + y
            ce = F.cross_entropy(y, labels, reduction="none")
            task_loss = task_loss + (sample_w * ce).sum()

    loss = task_loss / (B * K)
    if layer.rate_reg > 0:
        rate = torch.stack(spikes, 1).mean(dim=(0, 1))
        loss = loss + 0.5 * layer.rate_reg * ((rate - layer.target_rate) ** 2).sum()
    return loss, logits_sum / K


def bptt_backward(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Compute BPTT gradients into ``.grad`` (accumulating, like autograd).

    Drop-in replacement for ``model(x, labels=y)`` in a training loop.

    Returns:
        (logits, loss) with logits detached.
    """
    layer = _as_layer(model)
    loss, logits = bptt_loss(model, x, labels)
    loss.backward()
    # Masked recurrent entries never receive gradient (keeps sparsity fixed)
    if layer.recurrent_weights.weight.grad is not None:
        layer.recurrent_weights.weight.grad.mul_(layer.recurrent_mask)
    return logits.detach(), float(loss)


def _grads(layer: RecurrentSNNLayer) -> Dict[str, torch.Tensor]:
    return {
        "input": layer.input_weights.weight.grad.detach().clone(),
        "recurrent": layer.recurrent_weights.weight.grad.detach().clone(),
        "readout": layer.readout_weights.weight.grad.detach().clone(),
    }


def compare_gradients(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Return e-prop and BPTT gradients for the same batch, without side effects.

    Existing ``.grad`` values and the training/eval mode are restored.
    """
    layer = _as_layer(model)
    saved = {n: (p.grad.clone() if p.grad is not None else None) for n, p in layer.named_parameters()}
    was_training = layer.training
    layer.train()
    try:
        layer.zero_grad(set_to_none=True)
        layer(x, labels=labels)
        eprop = _grads(layer)
        layer.zero_grad(set_to_none=True)
        bptt_backward(layer, x, labels)
        bptt = _grads(layer)
    finally:
        for n, p in layer.named_parameters():
            p.grad = saved[n]
        layer.train(was_training)
    return {"eprop": eprop, "bptt": bptt}


def gradient_alignment(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, float]:
    """Cosine similarity between e-prop and BPTT gradients, per weight matrix."""
    g = compare_gradients(model, x, labels)
    out = {}
    for k in g["eprop"]:
        a, b = g["eprop"][k].flatten(), g["bptt"][k].flatten()
        denom = a.norm() * b.norm()
        out[k] = float(a @ b / denom) if denom > 0 else float("nan")
    return out
