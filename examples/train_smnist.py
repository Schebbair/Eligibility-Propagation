"""Minimal Sequential-MNIST example using snn_eprop.

Demonstrates how to use the library for a classification task:
  - Rate-coded input via PoissonEncoder
  - Single recurrent LIF/ALIF layer trained with e-prop
  - ConfusionAccumulator for correct epoch-level F1

This script has no task-specific logic inside the library itself —
all dataset handling, encoding, and the training loop live here.
Run from the repo root: python examples/train_smnist.py

Expected results (indicative, varies with random seed):
  ~85-92% test accuracy after 20 epochs with the default settings.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import snn_eprop
from snn_eprop import EpropSNN, PoissonEncoder
from snn_eprop.training import ConfusionAccumulator, EarlyStopping, eprop_step


# ── Hyperparameters ────────────────────────────────────────────────────────
SEQ_LEN    = 28           # Unroll MNIST row-by-row: 28 rows of 28 pixels
INPUT_SIZE = 28           # One row per timestep
HIDDEN     = 256
CLASSES    = 10
EPOCHS     = 20
BATCH      = 128
LR         = 1e-3
GAIN       = 1.0          # With threshold=1.0, gain=1.0 gives spike prob = pixel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Dataset ───────────────────────────────────────────────────────────────
transform = transforms.ToTensor()

train_ds = datasets.MNIST("data", train=True,  download=True, transform=transform)
test_ds  = datasets.MNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=2)


# ── Model + encoder ───────────────────────────────────────────────────────
encoder = PoissonEncoder(gain=GAIN)

model = EpropSNN(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN,
    output_size=CLASSES,
    lif_ratio=0.7,
    tau_mem=0.9,
    tau_adapt=0.95,
    tau_readout=0.9,
    threshold=1.0,
    adapt_scale=0.2,
    sparsity=0.8,
).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
stopper   = EarlyStopping(patience=5, mode="max")

print(f"snn_eprop {snn_eprop.__version__} | device={DEVICE}")
print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")


# ── Training loop ─────────────────────────────────────────────────────────
for epoch in range(1, EPOCHS + 1):

    # ── Train ─────────────────────────────────────────────────────────────
    model.train()
    train_cm = ConfusionAccumulator(num_classes=CLASSES)

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        # imgs: [B, 1, 28, 28] → sequence [B, 28, 28] (one row per step)
        x = imgs.squeeze(1)                   # [B, 28, 28]
        x_spikes = encoder(x)                 # Poisson draw: [B, 28, 28]

        logits, _ = model(x_spikes, labels=labels)

        # loss is computed only for logging — e-prop already set .grad
        loss = nn.functional.cross_entropy(logits, labels)

        eprop_step(model, optimizer, max_grad_norm=1.0)
        train_cm.update(logits.detach(), labels)

    # ── Evaluate ──────────────────────────────────────────────────────────
    model.eval()
    test_cm = ConfusionAccumulator(num_classes=CLASSES)

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            x_spikes = encoder(imgs.squeeze(1))
            logits, _ = model(x_spikes)
            test_cm.update(logits, labels)

    tr = train_cm.compute()
    te = test_cm.compute()

    print(
        f"Epoch {epoch:02d} | "
        f"Train Acc {tr['accuracy']:.3f} F1 {tr['f1_macro']:.3f} | "
        f"Test  Acc {te['accuracy']:.3f} F1 {te['f1_macro']:.3f}"
    )

    if stopper(te["accuracy"]):
        print(f"Early stop at epoch {epoch} (no improvement for {stopper.patience} epochs).")
        break

torch.save(model.state_dict(), "smnist_eprop.pt")
print("Saved smnist_eprop.pt")
