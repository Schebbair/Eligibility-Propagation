# Changelog

## 0.2.0 — 2026-11-03

Correctness release: the gradient is now *exactly* the e-prop gradient of
Bellec et al. (2020), verified against BPTT.

### Fixed
- Eligibility vectors now include the `(1 - tau_mem)` input factor used in the
  forward pass. Input/recurrent gradients were previously too large by
  `1/(1 - tau_mem)` (10x at the default) relative to the readout gradient,
  which distorted global-norm clipping.
- Eligibility traces are low-pass filtered with the readout leak
  (`F_kappa`, Bellec et al. eqs. 28–29). Without it the update is not the
  e-prop gradient when `tau_readout > 0`. (`filter_traces=False` keeps the
  old, cheaper approximation.)
- Pseudo-derivative normalised by the baseline threshold `v_th` (paper form)
  instead of the adaptive threshold.
- Refractoriness clamps the spike output only; the membrane keeps
  integrating (paper model). Previously the voltage was zeroed without the
  eligibility traces accounting for it.
- Default initialisation `W ~ N(0, scale^2/fan_in)` with configurable gains;
  the previous default produced a silent network on typical inputs.

### Added
- `snn_eprop.bptt`: autograd reference for the same model —
  `bptt_backward` (BPTT baseline), `compare_gradients`, `gradient_alignment`.
- Tests proving e-prop == BPTT (to float precision) without recurrent
  weights, for LIF, ALIF and mixed layers, with/without refractoriness,
  class weights, readout window and rate regularisation.
- `readout_steps`: loss and prediction on the last K steps.
- `rate_reg`, `target_rate`: firing-rate regulariser (Bellec et al.).
- Readout bias. `last_rate` / `last_loss` diagnostics.
- `benchmarks/`: sequential-MNIST benchmark (e-prop symmetric / random vs
  BPTT) with report generator. CI workflow.

### Changed
- e-prop gradients are *accumulated* into `.grad` (autograd semantics).
- Returned logits are the readout averaged over the readout window.
- Checkpoint format 2 (new hyperparameters); loading uses `weights_only=True`.

## 0.1.0
- Initial version.
