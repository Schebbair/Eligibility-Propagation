"""Sequential-MNIST benchmark: e-prop (symmetric / random) vs BPTT.

The *same* network (same init, same dynamics, same loss) is trained with
  * e-prop, symmetric feedback  (B = W_out^T)       -- Bellec et al. 2020
  * e-prop, random feedback     (fixed random B)    -- Bellec et al. 2020
  * BPTT with the same pseudo-derivative            -- upper reference

Task: row-wise sequential MNIST. The 28 rows of an image are presented one
after another; each row is shown for ``--row-repeat`` model steps as
Poisson spikes (spike probability = pixel intensity) on 28 input channels.
The loss is applied, and the readout averaged, over the last
``--readout-steps`` steps.

Protocol: hyperparameters are selected on a held-out validation split
(last 5 000 training images, ``--split val``); final numbers are reported on
the official 10 000-image test set (``--split test``, trained on all 60 000).

Example::

    python benchmarks/smnist.py --rule eprop --feedback symmetric --seed 0
    python benchmarks/smnist.py --rule bptt --seed 0

Writes one JSON file per run into --out-dir (default benchmarks/results).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import snn_eprop  # noqa: E402
from snn_eprop import EpropSNN, PoissonEncoder  # noqa: E402
from snn_eprop.bptt import bptt_backward, gradient_alignment  # noqa: E402
from snn_eprop.training import eprop_step  # noqa: E402


def load_mnist(root: str, split: str):
    from torchvision import datasets

    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)
    x_tr = tr.data.float() / 255.0
    y_tr = tr.targets
    if split == "val":
        return (x_tr[:55000], y_tr[:55000]), (x_tr[55000:], y_tr[55000:])
    return (x_tr, y_tr), (te.data.float() / 255.0, te.targets)


def to_sequence(imgs: torch.Tensor, row_repeat: int) -> torch.Tensor:
    """[B, 28, 28] -> [B, 28 * row_repeat, 28] (each row held row_repeat steps)."""
    return imgs.repeat_interleave(row_repeat, dim=1)


def build_model(args) -> EpropSNN:
    return EpropSNN(
        input_size=28,
        hidden_size=args.hidden,
        output_size=10,
        lif_ratio=args.lif_ratio,
        tau_mem=args.tau_mem,
        tau_adapt=args.tau_adapt,
        tau_readout=args.tau_readout,
        threshold=args.threshold,
        adapt_scale=args.adapt_scale,
        sparsity=args.sparsity,
        refractory_steps=args.refractory,
        feedback_type=args.feedback,
        feedback_scale=1.0 / args.hidden ** 0.5,
        readout_steps=args.readout_steps,
        rate_reg=args.rate_reg,
        target_rate=args.target_rate,
        input_scale=args.input_scale,
        recurrent_scale=args.recurrent_scale,
    )


def evaluate(model, encoder, x, y, args):
    model.eval()
    correct, n, rates = 0, 0, []
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            xb = encoder(to_sequence(x[i:i + 1000], args.row_repeat))
            logits, _ = model(xb)
            correct += int((logits.argmax(1) == y[i:i + 1000]).sum())
            n += len(xb)
            rates.append(float(model.last_rate.mean()))
    return correct / n, sum(rates) / len(rates)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule", choices=["eprop", "bptt"], default="eprop")
    p.add_argument("--feedback", choices=["symmetric", "random"], default="symmetric")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--lr-decay", type=float, default=0.8, help="per-epoch multiplicative decay")
    p.add_argument("--clip", type=float, default=0.0, help="global grad-norm clip (0 = off)")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lif-ratio", type=float, default=0.5)
    p.add_argument("--tau-mem", type=float, default=0.8)
    p.add_argument("--tau-adapt", type=float, default=0.995)
    p.add_argument("--tau-readout", type=float, default=0.8)
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--adapt-scale", type=float, default=0.5)
    p.add_argument("--sparsity", type=float, default=0.0)
    p.add_argument("--refractory", type=int, default=0)
    p.add_argument("--readout-steps", type=int, default=2)
    p.add_argument("--rate-reg", type=float, default=0.1)
    p.add_argument("--target-rate", type=float, default=0.05)
    p.add_argument("--input-scale", type=float, default=2.0)
    p.add_argument("--recurrent-scale", type=float, default=1.0)
    p.add_argument("--row-repeat", type=int, default=1)
    p.add_argument("--train-subset", type=int, default=0, help="use only N training images (0 = all)")
    p.add_argument("--align-every", type=int, default=200, help="measure e-prop/BPTT alignment every N batches")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "results"))
    p.add_argument("--tag", default="")
    args = p.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    (x_tr, y_tr), (x_ev, y_ev) = load_mnist(args.data, args.split)
    if args.train_subset:
        x_tr, y_tr = x_tr[: args.train_subset], y_tr[: args.train_subset]

    model = build_model(args)
    encoder = PoissonEncoder(gain=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args.lr_decay)

    name = f"{args.rule}" + (f"-{args.feedback}" if args.rule == "eprop" else "")
    run = {
        "method": name,
        "args": vars(args),
        "n_params": sum(int(p.numel()) for p in model.parameters()),
        "n_recurrent_active": int(model.layer.recurrent_mask.sum()),
        "snn_eprop_version": snn_eprop.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "epochs": [],
        "alignment": [],
    }
    print(f"[{name}] seed={args.seed} split={args.split} params={run['n_params']:,} "
          f"T={28 * args.row_repeat} threads={torch.get_num_threads()}", flush=True)

    # Fixed probe batch for gradient alignment (same spikes every time)
    probe_x = encoder(to_sequence(x_tr[:128], args.row_repeat))
    probe_y = y_tr[:128]

    step = 0
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(x_tr), generator=gen)
        t_start = time.time()
        tr_loss = tr_correct = tr_n = 0.0
        model.train()
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = encoder(to_sequence(x_tr[idx], args.row_repeat))
            yb = y_tr[idx]

            if args.align_every and step % args.align_every == 0:
                cos = gradient_alignment(model, probe_x, probe_y)
                run["alignment"].append({"step": step, "epoch": epoch - 1 + i / len(perm), **cos})

            if args.rule == "eprop":
                logits, _ = model(xb, labels=yb)
                loss = model.last_loss
            else:
                logits, loss = bptt_backward(model, xb, yb)
            eprop_step(model, opt, max_grad_norm=args.clip)

            tr_loss += loss * len(yb)
            tr_correct += int((logits.argmax(1) == yb).sum())
            tr_n += len(yb)
            step += 1
        sched.step()
        train_time = time.time() - t_start

        acc, rate = evaluate(model, encoder, x_ev, y_ev, args)
        rec = {
            "epoch": epoch,
            "train_loss": tr_loss / tr_n,
            "train_acc": tr_correct / tr_n,
            f"{args.split}_acc": acc,
            "rate": rate,
            "train_time_s": train_time,
        }
        run["epochs"].append(rec)
        last_cos = run["alignment"][-1] if run["alignment"] else {}
        print(f"[{name}] ep {epoch:02d} loss {rec['train_loss']:.3f} train {rec['train_acc']:.4f} "
              f"{args.split} {acc:.4f} rate {rate:.3f}/step "
              f"cos(in,rec)=({last_cos.get('input', float('nan')):.3f},"
              f"{last_cos.get('recurrent', float('nan')):.3f}) {train_time:.0f}s", flush=True)

    run["final_acc"] = run["epochs"][-1][f"{args.split}_acc"]
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    path = os.path.join(args.out_dir, f"{args.split}_{name}_s{args.seed}{tag}.json")
    with open(path, "w") as f:
        json.dump(run, f, indent=1)
    print(f"[{name}] saved {path}")


if __name__ == "__main__":
    main()
