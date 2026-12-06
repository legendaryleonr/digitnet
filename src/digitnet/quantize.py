"""Post-training int8 quantization (symmetric, per-tensor)."""
import numpy as np


def quantize_tensor(w):
    """Map floats to int8 in [-127, 127] using one scale for the whole tensor."""
    scale = float(np.abs(w).max()) / 127.0
    if scale == 0:
        scale = 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_tensor(q, scale):
    return q.astype(np.float64) * scale


def quantize_model(model):
    """Replace every weight matrix in-place with its int8 round-trip
    (simulates running the model with int8 weights). Returns stats."""
    total_fp32, total_int8 = 0, 0
    for p, _ in model.params():
        total_fp32 += p.size * 4
        if p.ndim >= 2:                    # weights get quantized, biases stay float
            q, scale = quantize_tensor(p)
            p[...] = dequantize_tensor(q, scale)
            total_int8 += p.size + 4       # 1 byte per weight + one float scale
        else:
            total_int8 += p.size * 4
    return {"fp32_bytes": total_fp32, "int8_bytes": total_int8}
