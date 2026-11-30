"""Convolutional layers in NumPy.

Images flow through these layers as (N, C, H, W): batch, channels, height, width.

Conv2D uses the "im2col" trick: every k x k patch of the input is unrolled into
a row of a matrix, so the whole convolution becomes one big matrix multiply
(the same reason GPUs are fast at convolutions: cuDNN does similar lowering).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .layers import Layer


class Conv2D(Layer):
    """2D convolution, stride 1, 'same' zero padding (output keeps H and W)."""

    def __init__(self, c_in, c_out, k=3, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        self.k, self.pad = k, k // 2
        fan_in = c_in * k * k
        self.W = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(c_out, c_in, k, k))
        self.b = np.zeros(c_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        p, k = self.pad, self.k
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        # windows: (N, C, H, W, k, k) -> rows of length C*k*k, one per output pixel
        win = sliding_window_view(xp, (k, k), axis=(2, 3))
        self.cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * k * k)
        self.x_shape = x.shape
        out = self.cols @ self.W.reshape(self.W.shape[0], -1).T + self.b
        return out.reshape(n, h, w, -1).transpose(0, 3, 1, 2)

    def backward(self, grad_out):
        n, c, h, w = self.x_shape
        k, p, f = self.k, self.pad, self.W.shape[0]
        g = grad_out.transpose(0, 2, 3, 1).reshape(-1, f)          # (N*H*W, F)
        self.dW[...] = (g.T @ self.cols).reshape(self.W.shape)
        self.db[...] = g.sum(axis=0)
        dcols = (g @ self.W.reshape(f, -1)).reshape(n, h, w, c, k, k)
        # col2im: add each patch's gradient back to the pixels it came from
        dxp = np.zeros((n, c, h + 2 * p, w + 2 * p))
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + h, j:j + w] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dxp[:, :, p:p + h, p:p + w]

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class MaxPool2D(Layer):
    """2x2 max pooling with stride 2 (halves H and W)."""

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        blocks = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.argmax = blocks.argmax(axis=-1)
        self.x_shape = x.shape
        return blocks.max(axis=-1)

    def backward(self, grad_out):
        n, c, h, w = self.x_shape
        # only the max element in each 2x2 block gets the gradient
        g = np.zeros((n, c, h // 2, w // 2, 4))
        np.put_along_axis(g, self.argmax[..., None], grad_out[..., None], axis=-1)
        return g.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


class Reshape(Layer):
    """Reshape each example, e.g. 64 pixels -> (1, 8, 8) image, or back to flat."""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def forward(self, x, training=True):
        self.in_shape = x.shape
        return x.reshape((x.shape[0],) + self.shape)

    def backward(self, grad_out):
        return grad_out.reshape(self.in_shape)
