import copy

import numpy as np

from digitnet import build_mlp, dequantize_tensor, quantize_model, quantize_tensor


def test_quantization_error_is_at_most_half_a_step():
    w = np.random.default_rng(0).normal(size=(50, 40))
    q, scale = quantize_tensor(w)
    assert q.dtype == np.int8 and np.abs(q).max() <= 127
    assert np.abs(dequantize_tensor(q, scale) - w).max() <= scale / 2 + 1e-12


def test_all_zero_tensor_does_not_divide_by_zero():
    q, scale = quantize_tensor(np.zeros((3, 3)))
    assert np.all(q == 0) and scale > 0


def test_quantized_model_mostly_agrees_with_float_model():
    rng = np.random.default_rng(1)
    model = build_mlp(dropout=0)
    x = rng.random((200, 64))
    before = model.predict(x)
    qmodel = copy.deepcopy(model)
    stats = quantize_model(qmodel)
    assert stats["int8_bytes"] < stats["fp32_bytes"] / 3
    assert (qmodel.predict(x) == before).mean() > 0.95
