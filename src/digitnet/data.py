"""Loading the digits dataset and data augmentation."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_splits(seed=0):
    """Return (X_tr, y_tr), (X_val, y_val), (X_te, y_te) with pixels scaled to 0..1."""
    d = load_digits()
    X, y = d.data / 16.0, d.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=seed)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te)


def shift(img, dy, dx):
    """Shift an 8x8 image with zero padding (no wrap-around)."""
    out = np.zeros_like(img)
    ys, yd = (slice(0, 8 - dy), slice(dy, 8)) if dy >= 0 else (slice(-dy, 8), slice(0, 8 + dy))
    xs, xd = (slice(0, 8 - dx), slice(dx, 8)) if dx >= 0 else (slice(-dx, 8), slice(0, 8 + dx))
    out[yd, xd] = img[ys, xs]
    return out


def augment(x, rng, p=0.5):
    """Shift each image by up to 1 pixel with probability p. Helps the demo
    handle digits that aren't perfectly centered."""
    imgs = x.reshape(-1, 8, 8)
    out = imgs.copy()
    for i in np.flatnonzero(rng.random(len(imgs)) < p):
        dy, dx = rng.integers(-1, 2, size=2)
        out[i] = shift(imgs[i], dy, dx)
    return out.reshape(-1, 64)
