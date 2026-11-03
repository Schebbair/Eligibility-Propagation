# snn-eprop

[![tests](https://github.com/Schebbair/Eligibility-Propagation/actions/workflows/tests.yml/badge.svg)](https://github.com/Schebbair/Eligibility-Propagation/actions/workflows/tests.yml)

Recurrent spiking neural networks (LIF + ALIF neurons) trained with
**e-prop** (eligibility propagation, Bellec et al. 2020) in PyTorch.

E-prop is an online, biologically plausible alternative to backpropagation
through time (BPTT). Each synapse keeps an *eligibility trace* that is
computed forward in time from locally available quantities. A neuron-specific
*learning signal*, broadcast from the output error, turns the trace into a
weight update. Nothing is propagated backward in time and no activity history
is stored.

* **Exact.** The implementation is tested to give *identical* gradients to
  BPTT (to float precision) in the setting where the e-prop theory says it
  must: no recurrent weights. That holds for LIF, ALIF and mixed layers, with
  refractoriness, class weights, a readout window and firing-rate
  regularisation. See [Verification](#verification).
* **BPTT reference included.** `snn_eprop.bptt` simulates the same network
  with autograd. Use it as a baseline, or to measure how well e-prop
  approximates the true gradient in your own task.
* **Ready to use.** A single `nn.Module`. Training is `model(x, labels=y)`
  followed by an ordinary optimizer step. Checkpoints carry the
  hyperparameters.

## Install

```bash
pip install -e .                 # library (needs torch>=2.0)
pip install -e ".[dev]"          # + pytest
pip install -e ".[benchmarks]"   # + torchvision, matplotlib
```

## Quick start

```python
import torch
from snn_eprop import EpropSNN, PoissonEncoder
from snn_eprop.training import eprop_step

model = EpropSNN(input_size=28, hidden_size=128, output_size=10,
                 lif_ratio=0.5, threshold=0.4, input_scale=2.0,
                 readout_steps=2, rate_reg=0.1, target_rate=0.05)
optim = torch.optim.Adam(model.parameters(), lr=5e-3)
encoder = PoissonEncoder()

model.train()
x = encoder(images)                  # [batch, time, 28] spikes (e.g. MNIST rows)
logits, _ = model(x, labels=y)       # simulation + online e-prop -> .grad
eprop_step(model, optim)             # (clip) + step + zero_grad

model.save("model.pt")               # weights AND hyperparameters
model = EpropSNN.load("model.pt")
```

A complete script is in [`examples/train_smnist.py`](examples/train_smnist.py).

Training the same model with BPTT, or checking the gradient against BPTT:

```python
from snn_eprop import bptt_backward, gradient_alignment

logits, loss = bptt_backward(model, x, y)        # BPTT gradients into .grad
print(gradient_alignment(model, x, y))           # cos(e-prop, BPTT) per weight matrix
```

## Model

For each model step *t* (Bellec et al. 2020, eqs. 6–11):

```
I_j^t     = Σ_i W^in_ji x_i^t + Σ_i W^rec_ji z_i^{t-1}
v_j^t     = α (v_j^{t-1} − z_j^{t-1} A_j^{t-1}) + (1 − α) I_j^t
A_j^t     = v_th + β_j a_j^t                          (β_j = 0 for LIF neurons)
z_j^t     = H(v_j^t − A_j^t)                          (0 while refractory)
a_j^{t+1} = ρ a_j^t + z_j^t
y_k^t     = κ y_k^{t-1} + Σ_j W^out_kj z_j^t + b_k
```

The e-prop update for input and recurrent weights is (eqs. 14, 28, 29):

```
e_ji^t   = ψ_j^t (ε^v_ji,t − β_j ε^a_ji,t)            eligibility trace
ē_ji^t   = κ ē_ji^{t-1} + e_ji^t                       filtered by the readout leak
L_j^t    = Σ_k B_jk (π_k^t − π*_k^t)                   learning signal
ΔW_ji   ∝ −Σ_t L_j^t ē_ji^t
```

`ψ` is the pseudo-derivative `γ/v_th · max(0, 1 − |v − A|/v_th)` with `γ = 0.3`.
`B = W_outᵀ` gives symmetric e-prop and a fixed random `B` gives random e-prop.

| argument | symbol | meaning |
|---|---|---|
| `tau_mem` | α | membrane decay per step |
| `tau_adapt` | ρ | threshold-adaptation decay per step |
| `tau_readout` | κ | readout leak per step |
| `threshold` | v_th | baseline threshold |
| `adapt_scale` | β | threshold jump per spike (ALIF) |
| `lif_ratio` | | fraction of neurons without adaptation |
| `readout_steps` | | loss and prediction on the last K steps |
| `rate_reg`, `target_rate` | c_reg, f* | `c_reg/2 Σ_j (f_j − f*)²` firing-rate regulariser |
| `feedback_type` | B | `"symmetric"` or `"random"` |

## Verification

`tests/` contains 60+ tests. The central ones are:

* **`test_eprop_equals_bptt_without_recurrence`** (24 parametrised cases).
  With `W_rec = 0` the e-prop learning signal is the exact total derivative
  dE/dz, so e-prop must equal BPTT. The tests require agreement to `1e-6`.
  Measured: the maximum absolute difference is about `1e-8`.
* **`test_unfiltered_traces_are_biased`**. Without the κ-filter, the update
  is *not* the gradient. This guards against regressing to that form.
* **`test_gradient_alignment_with_recurrence_is_high_but_not_exact`**. With
  recurrent weights, e-prop is an approximation: cosine similarity with BPTT
  is high but below 1.
* An end-to-end learning test, plus tests for state carry-over,
  checkpointing and gradient accumulation.

```bash
pytest -v
```

## Benchmark: sequential MNIST

The **same network** is trained three ways: same initialisation, dynamics,
loss and optimiser. Only the gradient changes.

**Task.** Row-wise sequential MNIST: the 28 image rows are shown one per
step (T = 28) as Poisson spikes on 28 input channels. The loss is applied
and the readout averaged over the last 2 steps.
**Network.** 128 recurrent neurons (64 LIF + 64 ALIF), fully connected,
21 258 parameters.
**Training.** Adam (lr 5·10⁻³, ×0.8 per epoch), batch 64, 12 epochs,
firing-rate regularisation (target 0.05 spikes/step).
**Protocol.** Hyperparameters were selected on a validation split (the last
5 000 training images, tuned with symmetric e-prop and shared by all
methods). The final models were trained on all 60 000 images and evaluated
once on the 10 000 test images. Three seeds each.

| Method | Test accuracy (mean ± std, 3 seeds) | Best seed | cos(∇e-prop, ∇BPTT) input / rec* | Firing rate |
|---|---|---|---|---|
| BPTT (same model, same ψ) | **95.67 ± 0.17 %** | 95.84 % | 1 | 0.086 spikes/step |
| e-prop, symmetric feedback | **92.95 ± 0.40 %** | 93.37 % | 0.78 / 0.82 | 0.080 spikes/step |
| e-prop, random feedback | **91.34 ± 0.45 %** | 91.65 % | 0.63 / 0.62 | 0.068 spikes/step |

\*Mean over the second half of training, measured on a fixed probe batch.
Full results, figures and per-epoch logs: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
Reproduce on a 12-core CPU in about 2 h with `bash benchmarks/run_all.sh`.

![accuracy](benchmarks/figures/accuracy.png)
![alignment](benchmarks/figures/alignment.png)

### Relation to the original literature

* **Bellec et al. 2020** (the e-prop paper) does **not** report MNIST. Its
  benchmarks are TIMIT, evidence accumulation, pattern generation and
  reinforcement-learning tasks. Its qualitative findings are
  *BPTT ≥ symmetric e-prop ≥ random e-prop*, with symmetric e-prop
  "approximating BPTT well". The table above reproduces that ordering.
  The gap between e-prop and BPTT here is 2.7 points (symmetric) and
  4.3 points (random).
* **Bellec et al. 2018** (LSNN, NeurIPS) is the reference sMNIST result for
  this neuron model. It uses the much harder **pixel-by-pixel** variant
  (784 steps) and trains with **BPTT** + DEEP R. The paper's Tables S1/S2
  report the following:

  | Network (BPTT, pixel-wise sMNIST) | Mean | Best |
  |---|---|---|
  | LSNN 100 ALIF + 120 LIF, 12 % conn., 2 ms/pixel | 93.8 % | 96.4 % |
  | LSNN 100 ALIF + 120 LIF, full conn., 2 ms/pixel | 90.5 % | 93.7 % |
  | LSNN 100 ALIF + 120 LIF, 12 % conn., 1 ms/pixel | 94.2 % | 94.7 % |
  | LIF only (220), full conn., 1 ms/pixel | 60.9 % | 63.3 % |

  Row-wise (28 steps) and pixel-wise (784 steps) sMNIST are **not directly
  comparable**, so do not read the two tables side by side as "ours vs
  theirs". What does carry over: an LSNN of similar size reaches the mid-90s
  with BPTT. ALIF neurons matter: in our validation sweep, an all-LIF
  network lost 5 points, mirroring the LSNN vs LIF gap above. And e-prop
  stays within a few points of BPTT.
* `benchmarks/smnist.py` exposes `--row-repeat`, `--hidden` and the other
  knobs, so longer or larger variants can be run.

## Things you need to know

1. **Gradients are computed inside `forward`.** In training mode with
   `labels`, `model(x, labels=y)` accumulates e-prop gradients into `.grad`.
   It never calls `loss.backward()`, so a loss you compute yourself is for
   logging only. Use `class_weights=` to weight classes; `model.last_loss`
   holds the loss e-prop is descending.
2. **Encoding is outside the model.** The input is `[batch, time, features]`
   (spikes or real-valued currents). Use `PoissonEncoder` or
   `LatencyEncoder`, or feed event-camera spikes directly.
3. **Time constants are per model step.** `real_tau = −dt / ln(tau)`.
4. **Initialisation matters for SNNs.** A silent network gets no learning
   signal. Monitor `model.last_rate` (spikes per step per neuron), and tune
   `threshold` / `input_scale` so the network fires.
5. **Memory and compute.** Exact e-prop keeps traces of shape
   `[batch, hidden, input]` and `[batch, hidden, hidden]`. That is constant in
   sequence length, unlike BPTT, but on a CPU with short sequences it is
   slower than BPTT. The benefit of e-prop is locality and online operation,
   not speed on a GPU. `filter_traces=False` drops the filtered traces at the
   cost of a biased update.
6. **State carry-over truncates learning.** `return_state=True` /
   `initial_state=` continue the neuron dynamics, but eligibility traces
   restart at each call.
7. **Symmetric feedback implies weight transport.** Use
   `feedback_type="random"` for the more biologically plausible variant.
8. **Checkpoints.** Use `model.save()` / `EpropSNN.load()`. A bare
   `state_dict` does not contain the time constants.

Limitations: a single recurrent layer, and no synaptic delays or DEEP R
rewiring.

## Citing

If you use this library, please cite the original e-prop paper and this
software (see [`CITATION.cff`](CITATION.cff)):

> Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R.,
> & Maass, W. (2020). A solution to the learning dilemma for recurrent networks
> of spiking neurons. *Nature Communications*, 11, 3625.
> https://doi.org/10.1038/s41467-020-17236-y

## License

MIT, see [LICENSE](LICENSE).
