# snn-eprop

Recurrent spiking neural networks (LIF + ALIF neurons) trained with the
**e-prop** learning rule in PyTorch. No autograd through time: gradients are
computed online from eligibility traces and written straight into `.grad`.

Reference: Bellec et al. (2020), *A solution to the learning dilemma for
recurrent networks of spiking neurons*, Nature Communications 11, 3625.

## Install

```bash
pip install -e .          # from the repository root
```

## Quick start

```python
import torch
from snn_eprop import EpropSNN, PoissonEncoder
from snn_eprop.training import eprop_step, ConfusionAccumulator

encoder = PoissonEncoder(gain=0.1)
model   = EpropSNN(input_size=784, hidden_size=256, output_size=10)
optim   = torch.optim.Adam(model.parameters(), lr=1e-3)

model.train()
logits, _ = model(encoder(x), labels=y)   # x: [batch, time, 784] in [0, 1]
eprop_step(model, optim)                  # clip + step + zero_grad

model.save("model.pt")                    # weights AND hyperparameters
model = EpropSNN.load("model.pt")
```

See `examples/train_smnist.py` for a complete loop.

## Design

- **No entry point.** This is a library; scripts live in `examples/`.
- **Encoding is outside the model.** The model consumes spike tensors
  `[batch, time, features]`. Use `PoissonEncoder`, `LatencyEncoder`, or feed
  event-camera spikes directly. To hold each frame for K model steps (more
  independent Poisson draws per frame), do `x.repeat_interleave(K, dim=1)`
  *before* encoding.
- **Pluggable surrogate gradients** (`piecewise_linear`, `fast_sigmoid`,
  `super_spike`).
- **Mixed LIF/ALIF layer** via `lif_ratio` (1.0 = all LIF, 0.0 = all ALIF).
- **Stateful inference**: `model(x, return_state=True)` returns the final state;
  pass it back as `initial_state=` to continue instead of restarting.

## Things you need to know

1. **The loss you compute is for logging only.** e-prop never calls
   `loss.backward()`. A weighted `nn.CrossEntropyLoss` therefore does *not*
   affect training; use the `class_weights` argument, which enters the e-prop
   learning signal.
2. **What is optimised.** The error is computed at *every* time step against the
   constant label, so the objective is the mean per-step cross-entropy, not a
   final-step loss. Predictions are read from the final step.
3. **Time constants are per model step.** `real_tau = -dt / ln(tau)`; the same
   `tau` means different real time if you change the step length.
4. **State carry-over truncates learning.** Neuron state can continue across
   calls, but eligibility traces restart at each call.
5. **Memory.** With ALIF neurons the adaptation eligibility trace is
   `[batch, hidden, input]` floats (about 3 GB at batch 256, hidden 256,
   input 12288). Pure-LIF layers (`lif_ratio=1.0`) avoid it entirely.
6. **Checkpoints.** Use `model.save()` / `EpropSNN.load()`. A plain
   `state_dict` does not contain `tau_*`, `threshold`, `adapt_scale`, so loading
   it into a model built with different values runs silently with wrong dynamics.
7. `symmetric` feedback (B = W_outᵀ) is the simplest option but implies weight
   transport; use `feedback_type="random"` if biological plausibility matters.

## Not included

Multi-layer networks, firing-rate regularisation, and the sequence-level
augmentation/data code from the original project. Single layer only.

## Status

- Verified: all modules compile; the in-place / split-einsum eligibility update
  is algebraically identical to the straightforward formulation (checked in
  NumPy to ~1e-14).
- **Not yet run with PyTorch:** the test suite in `tests/`. Run `pytest tests/ -v`.
  `tests/test_equivalence_with_model_mod.py` compares logits and gradients
  against the original `model_mod.py` (put it on `PYTHONPATH`); treat that
  test as the acceptance criterion for the refactor.
- No benchmark against the reference implementation of Bellec et al.

## License

`pyproject.toml` lists MIT as a placeholder. Choose the license you actually
want before publishing and add a `LICENSE` file.
