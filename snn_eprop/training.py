"""Task-agnostic training utilities.

These helpers are not tied to any specific dataset or task. They work with
any model that follows the EpropSNN interface (forward returns logits, writes
.grad internally when labels are supplied).

Typical training loop::

    from snn_eprop.training import ConfusionAccumulator, EarlyStopping, eprop_step

    stopper = EarlyStopping(patience=5, mode="max")

    for epoch in range(max_epochs):
        model.train()
        confusion = ConfusionAccumulator(num_classes=10)
        for x, y in train_loader:
            logits, _ = model(x, labels=y)
            eprop_step(model, optimizer)
            confusion.update(logits.detach(), y)
        train_metrics = confusion.compute()

        model.eval()
        val_confusion = ConfusionAccumulator(num_classes=10)
        with torch.no_grad():
            for x, y in val_loader:
                logits, _ = model(x)
                val_confusion.update(logits, y)
        val_metrics = val_confusion.compute()

        if stopper(val_metrics["f1_macro"]):
            print("Early stop.")
            break
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Gradient step helper
# ---------------------------------------------------------------------------

def eprop_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
) -> None:
    """Clip gradients and take one optimizer step.

    E-prop writes gradients directly to .grad inside model.forward(). This
    helper clips them and steps the optimizer. Call it immediately after the
    forward pass, before the next batch.

    Args:
        model:         The model whose .grad attributes were just written.
        optimizer:     The optimizer to step.
        max_grad_norm: Global L2 gradient norm clipping threshold.
    """
    if max_grad_norm > 0:
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class ConfusionAccumulator:
    """Accumulates per-class TP/FP/FN/TN across an epoch for correct pooled metrics.

    F1, precision and recall are ratios of sums, not averages of per-batch
    ratios. Averaging per-batch F1 gives systematically wrong results
    (especially with class imbalance). This class accumulates raw counts
    and computes the metrics once over the full epoch.

    Supports binary (num_classes=2) and multi-class (num_classes>2) tasks.
    For binary: returns F1 and precision/recall for class 1 (positive class).
    For multi-class: returns macro-averaged F1/precision/recall.

    Args:
        num_classes: Number of output classes.
    """

    def __init__(self, num_classes: int = 2) -> None:
        self.num_classes = num_classes
        self._tp = [0] * num_classes
        self._fp = [0] * num_classes
        self._fn = [0] * num_classes
        self._tn = [0] * num_classes
        self._total = 0

    def reset(self) -> None:
        self._tp = [0] * self.num_classes
        self._fp = [0] * self.num_classes
        self._fn = [0] * self.num_classes
        self._tn = [0] * self.num_classes
        self._total = 0

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """Accumulate counts for one batch.

        Args:
            logits: Raw model outputs. Shape: [batch, num_classes].
            labels: Ground-truth class indices. Shape: [batch].
        """
        preds = logits.argmax(dim=1).cpu()
        labels = labels.cpu()
        self._total += labels.numel()
        for c in range(self.num_classes):
            self._tp[c] += int(((preds == c) & (labels == c)).sum())
            self._fp[c] += int(((preds == c) & (labels != c)).sum())
            self._fn[c] += int(((preds != c) & (labels == c)).sum())
            self._tn[c] += int(((preds != c) & (labels != c)).sum())

    def compute(self) -> Dict[str, float]:
        """Compute pooled metrics from accumulated counts.

        Returns:
            Dict with keys:
              accuracy, precision, recall, f1  (binary: for positive class)
              f1_macro, precision_macro, recall_macro  (always present)
        """
        total = self._total or 1
        # Every correct prediction is a true positive for exactly one class.
        accuracy = sum(self._tp) / total

        per_class_p, per_class_r, per_class_f1 = [], [], []
        for c in range(self.num_classes):
            tp, fp, fn = self._tp[c], self._fp[c], self._fn[c]
            p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            per_class_p.append(p)
            per_class_r.append(r)
            per_class_f1.append(f1)

        n = self.num_classes
        result = {
            "accuracy":        accuracy,
            "precision_macro": sum(per_class_p)  / n,
            "recall_macro":    sum(per_class_r)  / n,
            "f1_macro":        sum(per_class_f1) / n,
        }

        if self.num_classes == 2:
            # Also expose the binary (class-1 positive) metrics directly
            result["precision"] = per_class_p[1]
            result["recall"]    = per_class_r[1]
            result["f1"]        = per_class_f1[1]

        return result


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs to wait before stopping after the last
                  improvement.
        min_delta: Minimum change to qualify as an improvement.
        mode:      "max" (higher is better, e.g. F1) or "min" (lower is
                   better, e.g. loss).
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:
        assert mode in {"max", "min"}
        self.patience  = patience
        self.min_delta = min_delta
        self.mode      = mode
        self._best: Optional[float] = None
        self._counter = 0

    @property
    def counter(self) -> int:
        """Number of epochs since last improvement."""
        return self._counter

    def __call__(self, value: float) -> bool:
        """Call with the current epoch's metric value.

        Returns:
            True if training should stop, False otherwise.
        """
        if self._best is None:
            self._best = value
            return False

        improved = (
            value > self._best + self.min_delta if self.mode == "max"
            else value < self._best - self.min_delta
        )

        if improved:
            self._best = value
            self._counter = 0
        else:
            self._counter += 1

        return self._counter >= self.patience
