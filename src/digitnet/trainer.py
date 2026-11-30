"""Training loop shared by train.py and the experiment scripts."""
import time
import numpy as np

from .data import augment
from .losses import SoftmaxCrossEntropy
from .optim import Adam


def fit(model, train, val, epochs=150, batch_size=64, lr=5e-3, weight_decay=1e-4,
        use_augment=True, seed=0, verbose=True):
    """Train with Adam and keep the weights from the best validation epoch.
    Returns a history dict."""
    (X_tr, y_tr), (X_val, y_val) = train, val
    rng = np.random.default_rng(seed)
    loss_fn = SoftmaxCrossEntropy()
    opt = Adam(model.params(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_acc": []}
    best_val, best_w, best_epoch = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(X_tr))
        Xa = augment(X_tr[idx], rng) if use_augment else X_tr[idx]
        ya = y_tr[idx]
        losses = []
        for s in range(0, len(Xa), batch_size):
            xb, yb = Xa[s:s + batch_size], ya[s:s + batch_size]
            losses.append(loss_fn.forward(model.forward(xb, training=True), yb))
            model.backward(loss_fn.backward())
            opt.step()
        val_acc = float((model.predict(X_val) == y_val).mean())
        history["train_loss"].append(float(np.mean(losses)))
        history["val_acc"].append(val_acc)
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            best_w = [p.copy() for p, _ in model.params()]
        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val_acc {val_acc:.4f}")
    for (p, _), w in zip(model.params(), best_w):
        p[...] = w
    history.update(best_val=best_val, best_epoch=best_epoch, seconds=time.time() - t0)
    return history
