"""Tests for snn_eprop.

Run with: pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import torch.nn as nn

from snn_eprop import (
    EpropSNN,
    RecurrentSNNLayer,
    LIFCell,
    ALIFCell,
    LIFState,
    PoissonEncoder,
    LatencyEncoder,
    piecewise_linear,
    fast_sigmoid,
    super_spike,
)
from snn_eprop.training import ConfusionAccumulator, EarlyStopping, eprop_step


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def small_model():
    return EpropSNN(input_size=16, hidden_size=8, output_size=3, lif_ratio=0.5)


@pytest.fixture
def batch():
    B, T, I = 4, 6, 16
    x = torch.rand(B, T, I)
    y = torch.randint(0, 3, (B,))
    return x, y


# ── Surrogate gradients ─────────────────────────────────────────────────────

@pytest.mark.parametrize("fn", [piecewise_linear, fast_sigmoid, super_spike])
def test_surrogate_shape_and_nonnegative(fn):
    v   = torch.randn(4, 8)
    thr = torch.ones_like(v)
    psi = fn(v, thr)
    assert psi.shape == v.shape
    assert (psi >= 0).all(), f"{fn.__name__} returned negative values"


def test_piecewise_linear_peak_at_threshold():
    thr = torch.tensor([[0.5]])
    psi_at_thr  = piecewise_linear(thr,        thr)  # v == theta
    psi_far     = piecewise_linear(thr + 10.0, thr)  # v far above
    assert psi_at_thr.item() > psi_far.item()


# ── Cells ───────────────────────────────────────────────────────────────────

def test_lif_cell_no_spike_below_threshold():
    cell  = LIFCell(threshold=1.0)
    state = LIFState.zeros(2, 4, device=torch.device("cpu"))
    # Feed zero current — voltage should stay at 0, no spikes
    out = cell(torch.zeros(2, 4), state)
    assert out.spikes.sum() == 0
    assert (out.voltage >= 0).all()


def test_lif_cell_spikes_above_threshold():
    cell  = LIFCell(tau_mem=0.0, threshold=0.1)  # tau=0: v = current each step
    state = LIFState.zeros(1, 1, device=torch.device("cpu"))
    # Large current should cause a spike
    out = cell(torch.tensor([[5.0]]), state)
    assert out.spikes.sum() > 0


def test_alif_cell_adaptation_grows():
    cell  = ALIFCell(tau_mem=0.0, threshold=0.1, adapt_scale=0.2)
    mask  = torch.ones(1)
    state = LIFState.zeros(1, 1, device=torch.device("cpu"))
    out1 = cell(torch.tensor([[5.0]]), state, mask)
    assert out1.spikes.item() == 1.0
    assert out1.adaptation.item() > 0.0, "Adaptation should grow after a spike"


def test_lif_neurons_have_zero_adaptation():
    """LIF neurons (adaptive_mask=0) must never accumulate adaptation."""
    cell = ALIFCell(tau_mem=0.0, threshold=0.1)
    mask = torch.zeros(4)   # all LIF
    state = LIFState.zeros(2, 4, device=torch.device("cpu"))
    out = cell(torch.full((2, 4), 5.0), state, mask)
    assert out.adaptation.sum() == 0.0


# ── Encoders ────────────────────────────────────────────────────────────────

def test_poisson_encoder_binary():
    enc = PoissonEncoder(gain=0.5)
    x   = torch.rand(8, 32)
    z   = enc(x)
    assert z.shape == x.shape
    assert set(z.unique().tolist()).issubset({0.0, 1.0})


def test_poisson_encoder_zero_input_no_spikes():
    enc = PoissonEncoder(gain=1.0)
    z   = enc(torch.zeros(4, 16))
    assert z.sum() == 0


def test_poisson_encoder_one_input_always_spikes():
    torch.manual_seed(0)
    enc = PoissonEncoder(gain=1.0)
    z   = enc(torch.ones(4, 16))
    assert z.sum() == 4 * 16


def test_latency_encoder_shape():
    enc = LatencyEncoder(steps=10)
    x   = torch.rand(3, 8)
    seq = enc.encode(x)
    assert seq.shape == (10, 3, 8)
    # Each neuron fires at most once
    assert (seq.sum(dim=0) <= 1).all()


# ── RecurrentSNNLayer ────────────────────────────────────────────────────────

def test_layer_eval_output_shape():
    layer = RecurrentSNNLayer(input_size=16, hidden_size=8, output_size=3)
    layer.eval()
    x = torch.bernoulli(torch.full((4, 6, 16), 0.1))
    with torch.no_grad():
        logits, traces = layer(x)
    assert logits.shape == (4, 3)
    assert traces is None


def test_layer_return_traces():
    layer = RecurrentSNNLayer(input_size=16, hidden_size=8, output_size=3)
    layer.eval()
    x = torch.bernoulli(torch.full((2, 5, 16), 0.1))
    with torch.no_grad():
        logits, traces = layer(x, return_traces=True)
    assert traces is not None
    assert traces["spikes"].shape == (2, 5, 8)
    assert traces["readout"].shape == (2, 5, 3)


def test_layer_eprop_sets_grads():
    layer = RecurrentSNNLayer(input_size=16, hidden_size=8, output_size=3, lif_ratio=0.5)
    layer.train()
    x = torch.bernoulli(torch.full((4, 6, 16), 0.3))
    y = torch.randint(0, 3, (4,))
    logits, _ = layer(x, labels=y)

    assert layer.input_weights.weight.grad is not None
    assert layer.recurrent_weights.weight.grad is not None
    assert layer.readout_weights.weight.grad is not None
    assert layer.input_weights.weight.grad.shape == (8, 16)
    assert layer.recurrent_weights.weight.grad.shape == (8, 8)


def test_layer_recurrent_gradient_respects_mask():
    """Masked-out connections must receive zero gradient."""
    layer = RecurrentSNNLayer(input_size=8, hidden_size=6, output_size=2, sparsity=0.5)
    layer.train()
    x = torch.bernoulli(torch.full((2, 4, 8), 0.3))
    y = torch.randint(0, 2, (2,))
    layer(x, labels=y)
    mask = layer.recurrent_mask
    grad = layer.recurrent_weights.weight.grad
    assert (grad[mask == 0] == 0).all(), "Masked connections should have zero gradient"


def test_layer_no_grad_in_eval():
    """In eval mode with no labels, .grad must not be set (no side effects)."""
    layer = RecurrentSNNLayer(input_size=8, hidden_size=6, output_size=2)
    layer.eval()
    # Clear any previous grads
    for p in layer.parameters():
        p.grad = None
    x = torch.bernoulli(torch.full((2, 4, 8), 0.3))
    with torch.no_grad():
        layer(x)
    for p in layer.parameters():
        assert p.grad is None, "Eval mode should not write gradients"


# ── EpropSNN (top-level model) ───────────────────────────────────────────────

def test_eprop_snn_train_step(small_model, batch):
    x, y = batch
    small_model.train()
    optimizer = torch.optim.Adam(small_model.parameters(), lr=1e-3)
    logits, _ = small_model(x, labels=y)
    assert logits.shape == (4, 3)
    eprop_step(small_model, optimizer)
    # After the step, grads should be zeroed
    for p in small_model.parameters():
        assert p.grad is None or (p.grad == 0).all()


def test_eprop_snn_state_reset(small_model, batch):
    """Two identical forward passes (eval, same Poisson draw) should give same logits."""
    x, _ = batch
    small_model.eval()
    torch.manual_seed(99)
    x_spikes = PoissonEncoder(gain=0.5)(x)
    with torch.no_grad():
        l1, _ = small_model(x_spikes)
        l2, _ = small_model(x_spikes)   # fresh state each call
    assert torch.allclose(l1, l2), "Identical input → identical output (deterministic eval)"


@pytest.fixture
def active_model():
    """A model whose default init actually spikes on dense random input."""
    torch.manual_seed(0)
    return EpropSNN(16, 8, 3, lif_ratio=0.5, threshold=0.3, input_scale=2.0, sparsity=0.0)


def test_stateful_inference_equals_one_long_pass(active_model):
    """Splitting a sequence in two and carrying the state must reproduce a single long pass."""
    active_model.eval()
    torch.manual_seed(0)
    x = torch.bernoulli(torch.full((2, 12, 16), 0.3))
    with torch.no_grad():
        _, tr_full = active_model(x, return_traces=True)
        _, _, state = active_model(x[:, :6], return_state=True)
        _, tr_split = active_model(x[:, 6:], initial_state=state, return_traces=True)
    assert tr_full["spikes"].sum() > 0, "test is vacuous if the network is silent"
    assert torch.allclose(tr_full["readout"][:, 6:], tr_split["readout"], atol=1e-6)


def test_fresh_state_differs_from_carried_state(active_model):
    """Sanity check that carrying state actually changes the result."""
    active_model.eval()
    torch.manual_seed(1)
    x = torch.bernoulli(torch.full((2, 12, 16), 0.5))
    with torch.no_grad():
        _, _, state = active_model(x[:, :6], return_state=True)
        carried, _ = active_model(x[:, 6:], initial_state=state)
        fresh, _ = active_model(x[:, 6:])
    assert not torch.allclose(carried, fresh)


def test_class_weights_reach_the_gradient():
    """Doubling every class weight must exactly double every e-prop gradient."""
    torch.manual_seed(0)
    a = RecurrentSNNLayer(8, 6, 2, lif_ratio=0.5, threshold=0.3, input_scale=2.0)
    b = RecurrentSNNLayer(8, 6, 2, lif_ratio=0.5, threshold=0.3, input_scale=2.0)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        b.class_weights.fill_(2.0)
    x = torch.bernoulli(torch.full((3, 5, 8), 0.4))
    y = torch.tensor([0, 1, 1])
    a.train(); b.train()
    a(x, labels=y); b(x, labels=y)
    assert a.input_weights.weight.grad.abs().sum() > 0, "vacuous: zero gradient"
    for name in ("input_weights", "recurrent_weights", "readout_weights"):
        ga = getattr(a, name).weight.grad
        gb = getattr(b, name).weight.grad
        assert torch.allclose(gb, 2 * ga, atol=1e-6), name


def test_save_load_restores_hyperparameters_and_outputs(tmp_path):
    m = EpropSNN(16, 8, 3, tau_mem=0.951, tau_adapt=0.9967, threshold=0.05,
                 adapt_scale=0.3, class_weights=[1.0, 0.9, 1.1])
    path = tmp_path / "m.pt"
    m.save(path)
    m2 = EpropSNN.load(path)
    assert m2.layer.tau_mem == 0.951
    assert m2.layer.tau_adapt == 0.9967
    assert m2.layer._cell.threshold == 0.05
    assert m2.layer._cell.adapt_scale == 0.3
    x = torch.bernoulli(torch.full((2, 6, 16), 0.3))
    m.eval(); m2.eval()
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0])


def test_latency_encoder_zero_input_never_spikes():
    seq = LatencyEncoder(steps=5).encode(torch.zeros(2, 4))
    assert seq.sum() == 0


# ── ConfusionAccumulator ─────────────────────────────────────────────────────

def test_confusion_binary_perfect():
    cm = ConfusionAccumulator(num_classes=2)
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([1, 0, 1])
    cm.update(logits, labels)
    m = cm.compute()
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["f1"]       == pytest.approx(1.0)


def test_confusion_binary_all_wrong():
    cm = ConfusionAccumulator(num_classes=2)
    logits = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    labels = torch.tensor([1, 1])
    cm.update(logits, labels)
    m = cm.compute()
    assert m["accuracy"] == pytest.approx(0.0)
    assert m["recall"]   == pytest.approx(0.0)


def test_confusion_reset():
    cm = ConfusionAccumulator(num_classes=2)
    cm.update(torch.tensor([[0.0, 1.0]]), torch.tensor([1]))
    cm.reset()
    m = cm.compute()
    assert m["accuracy"] == pytest.approx(0.0)


def test_confusion_multiclass():
    cm = ConfusionAccumulator(num_classes=3)
    # Predict class 0 for all, true labels spread across 0,1,2
    logits = torch.zeros(3, 3)   # all argmax = 0
    labels = torch.tensor([0, 1, 2])
    cm.update(logits, labels)
    m = cm.compute()
    # Only class-0 sample correct
    assert m["accuracy"] == pytest.approx(1 / 3)
    assert "f1_macro" in m


# ── EarlyStopping ─────────────────────────────────────────────────────────

def test_early_stopping_triggers():
    stopper = EarlyStopping(patience=2, mode="max")
    assert stopper(0.5) is False   # epoch 1: new best
    assert stopper(0.4) is False   # epoch 2: no improvement, counter=1
    assert stopper(0.3) is True    # epoch 3: no improvement, counter=2 → stop


def test_early_stopping_resets_on_improvement():
    stopper = EarlyStopping(patience=2, mode="max")
    stopper(0.5)   # best = 0.5
    stopper(0.4)   # counter = 1
    stopper(0.6)   # improvement → counter = 0, best = 0.6
    assert stopper.counter == 0
    assert stopper(0.5) is False   # counter = 1, not stopped yet


# ── E-prop vs BPTT ───────────────────────────────────────────────────────────
# Bellec et al. (2020): without recurrent connections, the e-prop learning
# signal is the exact dE/dz, so e-prop must equal BPTT (with the same
# pseudo-derivative and a detached reset) up to floating-point error.

from snn_eprop.bptt import bptt_backward, compare_gradients, gradient_alignment


def _exactness_layer(**kw):
    defaults = dict(sparsity=0.0, threshold=0.3, input_scale=2.0, adapt_scale=0.5)
    defaults.update(kw)
    layer = RecurrentSNNLayer(10, 12, 3, **defaults)
    with torch.no_grad():
        layer.recurrent_weights.weight.zero_()   # mask active, weights zero
    return layer


@pytest.mark.parametrize("lif_ratio", [1.0, 0.5, 0.0])
@pytest.mark.parametrize("rate_reg", [0.0, 0.5])
@pytest.mark.parametrize("readout_steps", [None, 4])
@pytest.mark.parametrize("refractory_steps", [0, 2])
def test_eprop_equals_bptt_without_recurrence(lif_ratio, rate_reg, readout_steps, refractory_steps):
    torch.manual_seed(0)
    layer = _exactness_layer(lif_ratio=lif_ratio, rate_reg=rate_reg,
                             readout_steps=readout_steps, refractory_steps=refractory_steps,
                             class_weights=[1.0, 2.0, 0.5])
    x = torch.bernoulli(torch.full((5, 15, 10), 0.4))
    y = torch.randint(0, 3, (5,))
    g = compare_gradients(layer, x, y)
    for k in ("input", "recurrent", "readout"):
        assert g["bptt"][k].abs().max() > 1e-4, f"vacuous: BPTT {k} gradient is zero"
        assert torch.allclose(g["eprop"][k], g["bptt"][k], atol=1e-6, rtol=1e-4), k


def test_unfiltered_traces_are_biased():
    """filter_traces=False is an approximation; it must differ from BPTT."""
    torch.manual_seed(0)
    layer = _exactness_layer(lif_ratio=0.5, filter_traces=False)
    x = torch.bernoulli(torch.full((5, 15, 10), 0.4))
    y = torch.randint(0, 3, (5,))
    g = compare_gradients(layer, x, y)
    assert not torch.allclose(g["eprop"]["input"], g["bptt"]["input"], atol=1e-4)


def test_eprop_loss_matches_bptt_loss():
    torch.manual_seed(0)
    layer = _exactness_layer(lif_ratio=0.5, rate_reg=0.3, readout_steps=5)
    x = torch.bernoulli(torch.full((4, 12, 10), 0.4))
    y = torch.randint(0, 3, (4,))
    layer.train()
    logits_e, _ = layer(x, labels=y)
    layer.zero_grad(set_to_none=True)
    logits_b, loss_b = bptt_backward(layer, x, y)
    assert layer.last_loss == pytest.approx(loss_b, rel=1e-5)
    assert torch.allclose(logits_e, logits_b, atol=1e-6)


def test_gradient_alignment_with_recurrence_is_high_but_not_exact():
    torch.manual_seed(0)
    layer = RecurrentSNNLayer(10, 32, 3, lif_ratio=0.5, sparsity=0.0,
                              threshold=0.3, input_scale=2.0, recurrent_scale=1.0)
    x = torch.bernoulli(torch.full((8, 20, 10), 0.4))
    y = torch.randint(0, 3, (8,))
    cos = gradient_alignment(layer, x, y)
    assert cos["readout"] == pytest.approx(1.0, abs=1e-5)
    assert 0.5 < cos["input"] < 1.0 - 1e-6
    assert 0.5 < cos["recurrent"] < 1.0 - 1e-6


def test_compare_gradients_has_no_side_effects():
    torch.manual_seed(0)
    layer = _exactness_layer()
    layer.eval()
    x = torch.bernoulli(torch.full((2, 5, 10), 0.4))
    y = torch.randint(0, 3, (2,))
    compare_gradients(layer, x, y)
    assert not layer.training
    assert all(p.grad is None for p in layer.parameters())


def test_eprop_accumulates_grads_like_autograd():
    torch.manual_seed(0)
    layer = _exactness_layer()
    layer.train()
    x = torch.bernoulli(torch.full((2, 5, 10), 0.4))
    y = torch.randint(0, 3, (2,))
    layer(x, labels=y)
    g1 = layer.input_weights.weight.grad.clone()
    layer(x, labels=y)
    assert torch.allclose(layer.input_weights.weight.grad, 2 * g1)


def test_eprop_learns_a_toy_task():
    """End-to-end: e-prop must solve a trivially separable temporal task."""
    torch.manual_seed(0)
    T, I = 20, 20
    def make(n):
        y = torch.randint(0, 2, (n,))
        p = torch.full((n, T, I), 0.02)
        p[y == 0, :, : I // 2] = 0.3
        p[y == 1, :, I // 2 :] = 0.3
        return torch.bernoulli(p), y
    model = EpropSNN(I, 32, 2, threshold=0.3, input_scale=2.0, readout_steps=5)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(60):
        x, y = make(32)
        model.train()
        model(x, labels=y)
        eprop_step(model, opt)
    x, y = make(256)
    model.eval()
    with torch.no_grad():
        acc = (model(x)[0].argmax(1) == y).float().mean()
    assert acc > 0.95


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        RecurrentSNNLayer(4, 4, 2, lif_ratio=1.5)
    with pytest.raises(ValueError):
        RecurrentSNNLayer(4, 4, 2, feedback_type="bogus")
    with pytest.raises(ValueError):
        RecurrentSNNLayer(4, 4, 2, readout_steps=0)
