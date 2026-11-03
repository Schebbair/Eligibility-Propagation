"""Minimal row-wise Sequential-MNIST example using snn_eprop.

  - Rows of the image are presented one after another (one row per step, T = 28)
    as Poisson spikes on 28 input channels.
  - One recurrent layer of LIF + ALIF neurons trained online with e-prop.
  - Loss and prediction on the last 2 time steps.

Run from the repo root:  python examples/train_smnist.py
For the full e-prop vs BPTT comparison, see benchmarks/smnist.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import snn_eprop
from snn_eprop import EpropSNN, PoissonEncoder
from snn_eprop.training import ConfusionAccumulator, eprop_step

ROW_REPEAT = 1      # model steps per image row -> T = 28
EPOCHS = 5
BATCH = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_ds = datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor())
test_ds = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1000)

encoder = PoissonEncoder()          # spike probability = pixel intensity


def encode(imgs):
    # [B, 1, 28, 28] -> [B, 28 * ROW_REPEAT, 28]: each row held for ROW_REPEAT steps
    return encoder(imgs.squeeze(1).repeat_interleave(ROW_REPEAT, dim=1))


model = EpropSNN(
    input_size=28, hidden_size=128, output_size=10,
    lif_ratio=0.5, tau_mem=0.8, tau_adapt=0.995, tau_readout=0.8,
    threshold=0.4, adapt_scale=0.5, sparsity=0.0,
    readout_steps=2, rate_reg=0.1, target_rate=0.05, input_scale=2.0,
).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

print(f"snn_eprop {snn_eprop.__version__} | device={DEVICE} | "
      f"{sum(p.numel() for p in model.parameters()):,} parameters")

for epoch in range(1, EPOCHS + 1):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        model(encode(imgs), labels=labels)     # e-prop: gradients computed online
        eprop_step(model, optimizer, max_grad_norm=0.0)
    scheduler.step()

    model.eval()
    cm = ConfusionAccumulator(num_classes=10)
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits, _ = model(encode(imgs))
            cm.update(logits, labels)
    m = cm.compute()
    print(f"epoch {epoch} | test acc {m['accuracy']:.4f} | macro-F1 {m['f1_macro']:.4f} | "
          f"rate {model.last_rate.mean():.3f} spikes/step")

model.save("smnist_eprop.pt")   # weights + hyperparameters; EpropSNN.load() restores both
print("saved smnist_eprop.pt")
