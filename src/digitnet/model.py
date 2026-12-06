"""Sequential model container, model builders, and weight export."""
import json
import numpy as np

from .layers import Dense, ReLU, Dropout
from .conv import Conv2D, MaxPool2D, Reshape


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training=training)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params(self):
        return [pg for layer in self.layers for pg in layer.params()]

    def n_params(self):
        return int(sum(p.size for p, _ in self.params()))

    def predict(self, x, batch_size=512):
        out = [self.forward(x[i:i + batch_size], training=False).argmax(axis=1)
               for i in range(0, len(x), batch_size)]
        return np.concatenate(out)

    def describe(self):
        """List of layers as plain dicts (used for JSON export and the browser demo)."""
        spec = []
        for l in self.layers:
            if isinstance(l, Dense):
                spec.append({"type": "dense", "W": l.W, "b": l.b})
            elif isinstance(l, Conv2D):
                spec.append({"type": "conv", "W": l.W, "b": l.b})
            elif isinstance(l, ReLU):
                spec.append({"type": "relu"})
            elif isinstance(l, MaxPool2D):
                spec.append({"type": "maxpool"})
            elif isinstance(l, Reshape):
                spec.append({"type": "reshape", "shape": list(l.shape)})
            # Dropout does nothing at inference time, so it is skipped
        return spec

    def export_json(self, path, meta=None, quantize=False):
        """Save the network for the browser demo. With quantize=True, weights are
        stored as int8 plus one float scale per tensor (about 4x smaller)."""
        from .quantize import quantize_tensor  # local import avoids a cycle
        layers = []
        for s in self.describe():
            s = dict(s)
            for key in ("W", "b"):
                if key in s:
                    arr = s[key]
                    if quantize and key == "W":
                        q, scale = quantize_tensor(arr)
                        s[key] = {"q": q.ravel().tolist(), "scale": float(scale), "shape": list(arr.shape)}
                    else:
                        s[key] = {"data": arr.ravel().round(6).tolist(), "shape": list(arr.shape)}
            layers.append(s)
        with open(path, "w") as f:
            json.dump({"layers": layers, "meta": meta or {}}, f, separators=(",", ":"))


def build_mlp(n_in=64, hidden=(128, 64), n_out=10, dropout=0.2, seed=0):
    rng = np.random.default_rng(seed)
    layers, prev = [], n_in
    for h in hidden:
        layers += [Dense(prev, h, rng), ReLU()]
        if dropout > 0:
            layers.append(Dropout(dropout, np.random.default_rng(seed + 100 + h)))
        prev = h
    layers.append(Dense(prev, n_out, rng))
    return Sequential(layers)


def build_cnn(channels=(16, 32), hidden=64, n_out=10, dropout=0.2, seed=0):
    """64 pixels -> 1x8x8 -> conv/relu/pool -> conv/relu/pool -> dense -> 10 scores."""
    rng = np.random.default_rng(seed)
    c1, c2 = channels
    layers = [
        Reshape((1, 8, 8)),
        Conv2D(1, c1, 3, rng), ReLU(), MaxPool2D(),     # -> c1 x 4 x 4
        Conv2D(c1, c2, 3, rng), ReLU(), MaxPool2D(),    # -> c2 x 2 x 2
        Reshape((c2 * 4,)),
        Dense(c2 * 4, hidden, rng), ReLU(),
    ]
    if dropout > 0:
        layers.append(Dropout(dropout, np.random.default_rng(seed + 7)))
    layers.append(Dense(hidden, n_out, rng))
    return Sequential(layers)
