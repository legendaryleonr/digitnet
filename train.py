"""Train a from-scratch model on the scikit-learn digits dataset.

Usage:
    python train.py                 # MLP (default)
    python train.py --model cnn     # convolutional network
    python train.py --model cnn --epochs 20   # quick run
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from digitnet import build_cnn, build_mlp, fit, load_splits  # noqa: E402


def plot_curves(history, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(history["train_loss"]); ax[0].set_title(f"{title}: training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(history["val_acc"]); ax[1].set_title(f"{title}: validation accuracy"); ax[1].set_xlabel("epoch")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_confusion(y_true, y_pred, path, title):
    cm = confusion_matrix(y_true, y_pred)
    fig, a = plt.subplots(figsize=(5, 4.5))
    im = a.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            a.text(j, i, cm[i, j], ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    a.set_xticks(range(10)); a.set_yticks(range(10))
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(f"{title}: confusion matrix (test)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    ap.add_argument("--epochs", type=int, default=None, help="default: 150 for mlp, 60 for cnn")
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-augment", action="store_true")
    args = ap.parse_args()
    epochs = args.epochs or (150 if args.model == "mlp" else 60)

    os.makedirs("results", exist_ok=True)
    os.makedirs("demo", exist_ok=True)
    train, val, (X_te, y_te) = load_splits(args.seed)

    model = build_mlp(seed=args.seed) if args.model == "mlp" else build_cnn(seed=args.seed)
    print(f"{args.model}: {model.n_params():,} parameters")
    hist = fit(model, train, val, epochs=epochs, lr=args.lr,
               use_augment=not args.no_augment, seed=args.seed)
    y_pred = model.predict(X_te)
    test_acc = float((y_pred == y_te).mean())

    X_tr, y_tr = train
    metrics = {
        "model": args.model,
        "params": model.n_params(),
        "test_acc": round(test_acc, 4),
        "best_val_acc": round(hist["best_val"], 4),
        "best_epoch": hist["best_epoch"],
        "epochs": epochs,
        "train_seconds": round(hist["seconds"], 1),
        "baselines": {
            "logistic_regression": round(float(LogisticRegression(max_iter=2000).fit(X_tr, y_tr).score(X_te, y_te)), 4),
            "sklearn_mlp": round(float(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                                     random_state=args.seed).fit(X_tr, y_tr).score(X_te, y_te)), 4),
        },
    }
    print(json.dumps(metrics, indent=2))
    tag = args.model
    with open(f"results/metrics_{tag}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    plot_curves(hist, f"results/training_curves_{tag}.png", tag.upper())
    plot_confusion(y_te, y_pred, f"results/confusion_matrix_{tag}.png", tag.upper())
    # int8 weights for the browser demo: ~4x smaller download, same predictions
    model.export_json(f"demo/weights_{tag}.json", meta={"model": tag, "test_acc": test_acc,
                                                         "params": model.n_params()}, quantize=True)
    print(f"saved results/*_{tag}.* and demo/weights_{tag}.json")


if __name__ == "__main__":
    main()
