"""Gradient checks and correctness tests for the convolution layers."""
import numpy as np
from scipy.signal import correlate

from digitnet import Conv2D, MaxPool2D, Reshape, Dense, ReLU, Sequential, SoftmaxCrossEntropy, build_cnn
from test_gradients import numerical_grad, rel_error


def test_conv_matches_scipy():
    """Our im2col convolution should equal a direct cross-correlation."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 6, 6))
    conv = Conv2D(3, 4, 3, rng)
    conv.b[:] = rng.normal(size=4)
    out = conv.forward(x)
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    for n in range(2):
        for f in range(4):
            ref = correlate(xp[n], conv.W[f], mode="valid")[0] + conv.b[f]
            assert np.allclose(out[n, f], ref)


def test_cnn_gradients_match_numerical():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3, 1 * 4 * 4))
    y = rng.integers(0, 3, size=3)
    model = Sequential([
        Reshape((1, 4, 4)),
        Conv2D(1, 2, 3, rng), ReLU(), MaxPool2D(),
        Conv2D(2, 3, 3, rng), ReLU(),
        Reshape((3 * 2 * 2,)),
        Dense(12, 3, rng),
    ])
    loss_fn = SoftmaxCrossEntropy()

    def loss():
        return loss_fn.forward(model.forward(x), y)

    loss()
    dx = model.backward(loss_fn.backward())
    for p, g in model.params():
        assert rel_error(g, numerical_grad(loss, p)) < 1e-5
    assert rel_error(dx, numerical_grad(loss, x)) < 1e-5


def test_maxpool_routes_gradient_to_max_only():
    x = np.array([[[[1., 2.], [4., 3.]]]])
    pool = MaxPool2D()
    assert pool.forward(x).item() == 4.0
    g = pool.backward(np.ones((1, 1, 1, 1)))
    assert np.array_equal(g, np.array([[[[0., 0.], [1., 0.]]]]))


def test_build_cnn_output_shape():
    model = build_cnn()
    out = model.forward(np.zeros((5, 64)), training=False)
    assert out.shape == (5, 10)
