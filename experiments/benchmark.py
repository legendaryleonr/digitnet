"""Inference benchmark: int8 quantization, float32 vs float64, and im2col vs naive conv.

Usage:  python experiments/benchmark.py
Timings depend on the machine; the ratios are what matter.
"""
import copy
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from digitnet import Conv2D, build_cnn, build_mlp, fit, load_splits, quantize_model  # noqa: E402


def time_it(fn, repeats=30):
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); times.append(time.perf_counter() - t)
    return float(np.median(times))


def cast_model(model, dtype):
    m = copy.deepcopy(model)
    for layer in m.layers:
        for attr in ("W", "b"):
            if hasattr(layer, attr):
                setattr(layer, attr, getattr(layer, attr).astype(dtype))
    return m


def naive_conv(x, W, b):
    """Convolution with a Python loop over every output pixel (vectorized only over
    batch and channels), to compare against doing it all as one im2col matmul."""
    n, c, h, w = x.shape
    f, _, k, _ = W.shape
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    out = np.empty((n, f, h, w))
    for i in range(h):
        for j in range(w):
            patch = xp[:, :, i:i + k, j:j + k].reshape(n, -1)
            out[:, :, i, j] = patch @ W.reshape(f, -1).T + b
    return out


def main():
    train, val, (X_te, y_te) = load_splits(0)
    report = {"machine": f"{platform.processor() or platform.machine()}, numpy {np.__version__}"}

    for name, build, epochs in [("mlp", build_mlp, 150), ("cnn", build_cnn, 60)]:
        model = build(seed=0)
        fit(model, train, val, epochs=epochs, seed=0, verbose=False)
        acc = float((model.predict(X_te) == y_te).mean())
        qmodel = copy.deepcopy(model)
        sizes = quantize_model(qmodel)
        qacc = float((qmodel.predict(X_te) == y_te).mean())
        agree = float((qmodel.predict(X_te) == model.predict(X_te)).mean())

        x1 = X_te[:1]
        m32 = cast_model(model, np.float32)
        X32 = X_te.astype(np.float32)
        report[name] = {
            "params": model.n_params(),
            "test_acc_float": round(acc, 4),
            "test_acc_int8": round(qacc, 4),
            "prediction_agreement": round(agree, 4),
            "weights_kb_fp32": round(sizes["fp32_bytes"] / 1024, 1),
            "weights_kb_int8": round(sizes["int8_bytes"] / 1024, 1),
            "latency_ms_batch1": round(1000 * time_it(lambda: model.forward(x1, training=False)), 3),
            "latency_ms_batch360_fp64": round(1000 * time_it(lambda: model.forward(X_te, training=False)), 3),
            "latency_ms_batch360_fp32": round(1000 * time_it(lambda: m32.forward(X32, training=False)), 3),
        }
        print(name, json.dumps(report[name], indent=2))

    # im2col vs naive loops, on a realistic batch
    rng = np.random.default_rng(0)
    conv = Conv2D(16, 32, 3, rng)
    x = rng.normal(size=(256, 16, 8, 8))
    assert np.allclose(conv.forward(x), naive_conv(x, conv.W, conv.b))
    t_fast = time_it(lambda: conv.forward(x))
    t_naive = time_it(lambda: naive_conv(x, conv.W, conv.b), repeats=10)
    report["conv_im2col_ms"] = round(1000 * t_fast, 3)
    report["conv_naive_loops_ms"] = round(1000 * t_naive, 3)
    report["conv_speedup"] = round(t_naive / t_fast, 1)
    print(f"conv 16->32 on 256x16x8x8: im2col {1000*t_fast:.2f} ms, naive {1000*t_naive:.2f} ms "
          f"({t_naive / t_fast:.1f}x)")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "benchmark.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
