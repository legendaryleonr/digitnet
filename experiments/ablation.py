"""Ablation study: which design choices actually matter?

Trains MLP and CNN, with and without shift augmentation, over several random
seeds (each seed also changes the train/test split), and reports mean +- std of:
  - clean test accuracy
  - accuracy when every test image is shifted by 1 pixel (all 8 directions)
  - accuracy when shifted by 2 pixels

Usage:  python experiments/ablation.py            (5 seeds, ~2 min on a laptop)
        python experiments/ablation.py --seeds 2  (quick)
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from digitnet import build_cnn, build_mlp, fit, load_splits  # noqa: E402
from digitnet.data import shift  # noqa: E402

CONFIGS = {
    "MLP":             dict(build=build_mlp, epochs=150, augment=False),
    "MLP + augment":   dict(build=build_mlp, epochs=150, augment=True),
    "CNN":             dict(build=build_cnn, epochs=60, augment=False),
    "CNN + augment":   dict(build=build_cnn, epochs=60, augment=True),
}


def shifted_accuracy(model, X, y, k):
    """Average accuracy over the 8 directions of a k-pixel shift."""
    imgs = X.reshape(-1, 8, 8)
    accs = []
    for dy, dx in itertools.product((-k, 0, k), repeat=2):
        if dy == dx == 0:
            continue
        Xs = np.stack([shift(im, dy, dx) for im in imgs]).reshape(-1, 64)
        accs.append((model.predict(Xs) == y).mean())
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    raw = {name: {"clean": [], "shift1": [], "shift2": []} for name in CONFIGS}
    params = {}
    for name, cfg in CONFIGS.items():
        for seed in range(args.seeds):
            train, val, (X_te, y_te) = load_splits(seed)
            model = cfg["build"](seed=seed)
            params[name] = model.n_params()
            fit(model, train, val, epochs=cfg["epochs"], use_augment=cfg["augment"], seed=seed, verbose=False)
            raw[name]["clean"].append(float((model.predict(X_te) == y_te).mean()))
            raw[name]["shift1"].append(shifted_accuracy(model, X_te, y_te, 1))
            raw[name]["shift2"].append(shifted_accuracy(model, X_te, y_te, 2))
            print(f"{name:14s} seed {seed}: clean {raw[name]['clean'][-1]:.4f}  "
                  f"shift1 {raw[name]['shift1'][-1]:.4f}  shift2 {raw[name]['shift2'][-1]:.4f}")

    summary = {n: {m: [float(np.mean(v)), float(np.std(v))] for m, v in r.items()} for n, r in raw.items()}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "ablation.json"), "w") as f:
        json.dump({"seeds": args.seeds, "params": params, "summary": summary, "raw": raw}, f, indent=2)

    lines = [f"Mean ± std over {args.seeds} seeds (each seed = different split + init).\n",
             "| Model | Params | Clean test acc | Shifted 1px | Shifted 2px |",
             "|---|---|---|---|---|"]
    for n, s in summary.items():
        cell = lambda m: f"{100 * s[m][0]:.1f} ± {100 * s[m][1]:.1f}%"
        lines.append(f"| {n} | {params[n]:,} | {cell('clean')} | {cell('shift1')} | {cell('shift2')} |")
    table = "\n".join(lines)
    with open(os.path.join(ROOT, "results", "ablation.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)

    # grouped bar chart
    names, metrics = list(summary), ["clean", "shift1", "shift2"]
    labels = {"clean": "clean", "shift1": "shifted 1px", "shift2": "shifted 2px"}
    x = np.arange(len(metrics)); w = 0.2
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, n in enumerate(names):
        means = [100 * summary[n][m][0] for m in metrics]
        stds = [100 * summary[n][m][1] for m in metrics]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=stds, capsize=3, label=n)
    ax.set_xticks(x, [labels[m] for m in metrics]); ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100); ax.legend(loc="upper right", fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Ablation: architecture × augmentation, robustness to shifted digits")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "ablation.png"), dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
