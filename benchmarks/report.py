"""Aggregate benchmark JSON files into a Markdown table and figures.

    python benchmarks/report.py                    # reads benchmarks/results/test_*.json

Outputs benchmarks/RESULTS.md, benchmarks/figures/accuracy.png and
benchmarks/figures/alignment.png.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# Validated categorical slots 1-3 (blue, orange, aqua); fixed per method.
COLORS = {"bptt": "#2a78d6", "eprop-symmetric": "#eb6834", "eprop-random": "#1baf7a"}
LABELS = {"bptt": "BPTT", "eprop-symmetric": "e-prop (symmetric)", "eprop-random": "e-prop (random)"}
ORDER = ["bptt", "eprop-symmetric", "eprop-random"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def mean_std(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def load(pattern):
    runs = defaultdict(list)
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            r = json.load(fh)
        runs[r["method"]].append(r)
    return runs


def table(runs, split):
    key = f"{split}_acc"
    lines = [
        f"| Method | {split.capitalize()} accuracy (mean ± std) | Best seed | Seeds | "
        "Firing rate (spikes/step) | cos(e-prop, BPTT) input / rec | Train time / epoch |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in ORDER:
        if m not in runs:
            continue
        rs = runs[m]
        accs = [r["epochs"][-1][key] * 100 for r in rs]
        mu, sd = mean_std(accs)
        rate = st.mean(r["epochs"][-1]["rate"] for r in rs)
        tt = st.mean(st.mean(e["train_time_s"] for e in r["epochs"]) for r in rs)
        al = [a for r in rs for a in r["alignment"] if a["epoch"] >= r["args"]["epochs"] / 2]
        cos = (f"{st.mean(a['input'] for a in al):.3f} / {st.mean(a['recurrent'] for a in al):.3f}"
               if al and m != "bptt" else "1 (exact)" if m == "bptt" else "–")
        lines.append(f"| {LABELS[m]} | **{mu:.2f} ± {sd:.2f} %** | {max(accs):.2f} % | {len(rs)} | "
                     f"{rate:.3f} | {cos} | {tt / 60:.1f} min |")
    return "\n".join(lines)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy(runs, split, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    key = f"{split}_acc"
    for m in ORDER:
        if m not in runs:
            continue
        rs = runs[m]
        n = min(len(r["epochs"]) for r in rs)
        ep = list(range(1, n + 1))
        per = [[r["epochs"][i][key] * 100 for r in rs] for i in range(n)]
        mu = [st.mean(p) for p in per]
        lo = [min(p) for p in per]
        hi = [max(p) for p in per]
        c = COLORS[m]
        ax.fill_between(ep, lo, hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(ep, mu, color=c, linewidth=2, label=LABELS[m], marker="o", markersize=4)
        ax.annotate(f"{mu[-1]:.1f}%", (ep[-1], mu[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    _style(ax)
    ax.set_xlabel("Epoch", color=INK2, fontsize=9)
    ax.set_ylabel(f"{split.capitalize()} accuracy (%)", color=INK2, fontsize=9)
    ax.set_title("Row-wise sequential MNIST — mean over seeds (band: min–max)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_alignment(runs, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=150, sharey=True)
    for ax, wkey, title in zip(axes, ("input", "recurrent"), ("Input weights", "Recurrent weights")):
        for m in ("eprop-symmetric", "eprop-random"):
            pts = defaultdict(list)
            for r in runs.get(m, []):
                for a in r["alignment"]:
                    pts[round(a["epoch"], 3)].append(a[wkey])
            if not pts:
                continue
            xs = sorted(pts)
            ax.plot(xs, [st.mean(pts[x]) for x in xs], color=COLORS[m], linewidth=2, label=LABELS[m])
        ax.axhline(1.0, color=INK2, linewidth=1, linestyle=":")
        _style(ax)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
    axes[0].set_ylabel("cos(e-prop grad, BPTT grad)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    fig.suptitle("Gradient alignment with BPTT during training (fixed probe batch)",
                 color=INK, fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--results", default=os.path.join(HERE, "results"))
    args = p.parse_args()

    runs = load(os.path.join(args.results, f"{args.split}_*.json"))
    if not runs:
        raise SystemExit("no result files found")
    fig_dir = os.path.join(HERE, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_accuracy(runs, args.split, os.path.join(fig_dir, "accuracy.png"))
    plot_alignment(runs, os.path.join(fig_dir, "alignment.png"))

    any_run = next(iter(runs.values()))[0]
    md = [
        "# Benchmark results",
        "",
        "Generated by `benchmarks/report.py` from the JSON files in `benchmarks/results/`.",
        "",
        table(runs, args.split),
        "",
        f"Setup: hidden={any_run['args']['hidden']}, epochs={any_run['args']['epochs']}, "
        f"T={28 * any_run['args']['row_repeat']} steps, params={any_run['n_params']:,}, "
        f"torch {any_run['torch']}, {any_run['threads']} CPU threads, {any_run['platform']}.",
        "",
        "![accuracy](figures/accuracy.png)",
        "",
        "![alignment](figures/alignment.png)",
    ]
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
