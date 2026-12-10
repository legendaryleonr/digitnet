# DigitNet

**A deep learning library written from scratch in NumPy (no PyTorch, no TensorFlow), with convolutional layers, backprop, Adam and int8 quantization, plus a live demo that runs two models in the browser.**

[![tests](https://github.com/legendaryleonr/digitnet/actions/workflows/tests.yml/badge.svg)](https://github.com/legendaryleonr/digitnet/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![frameworks](https://img.shields.io/badge/deep%20learning%20framework-none%20(NumPy%20only)-orange)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

### [▶ Try the live demo](https://legendaryleonr.github.io/digitnet/)

<img src="docs/demo.gif" width="760" alt="Drawing digits in the demo: the MLP and CNN predict live">

## At a glance

- **Built from scratch:** Dense, Conv2D (im2col), MaxPool, Dropout, softmax cross-entropy, SGD and Adam, each with a hand-written backward pass.
- **Verified:** 11 tests check every gradient against finite differences and the conv layer against SciPy. CI runs them on every push.
- **Key finding:** shifting a digit by 1 pixel drops the MLP from 98% to 35%. The CNN keeps 56%, and with augmentation both reach about 95% (5-seed ablation).
- **Deployment:** int8 quantization makes the weights 4× smaller with 0 predictions changed. The in-browser JS inference matches Python's test accuracy exactly.

The goal was to understand what PyTorch does under the hood by building it myself, checking every gradient numerically, and then running experiments to see which design choices actually matter.

## Results

### Ablation: what actually matters?
Each seed changes both the train/test split and the initialization. Mean ± std over 5 seeds:

| Model | Params | Clean test acc | Shifted 1px | Shifted 2px |
|---|---|---|---|---|
| MLP | 17,226 | 98.2 ± 0.6% | 34.8 ± 0.6% | 10.2 ± 0.3% |
| MLP + augment | 17,226 | 98.6 ± 0.7% | 94.9 ± 1.1% | 24.5 ± 2.2% |
| CNN | 13,706 | 98.6 ± 0.6% | 55.7 ± 3.4% | 20.9 ± 1.2% |
| CNN + augment | 13,706 | 98.6 ± 0.6% | 95.5 ± 1.1% | 41.4 ± 4.4% |

![Ablation](results/ablation.png)

What I took from this:
1. **On clean, centered digits every variant is about the same (~98.5%).** Clean accuracy alone would have hidden every interesting difference.
2. **Shifting a digit by 1 pixel breaks the plain MLP (98% → 35%).** It learned "ink at pixel (3,4)", not "a loop on top". The CNN without augmentation keeps 56%, because the same filters are applied at every position.
3. **Augmentation (random 1px shifts) is the biggest lever,** bringing both models to about 95% on 1px shifts.
4. **Beyond the augmentation range (2px), the CNN generalizes much better (41% vs 25%).** Augmentation teaches the MLP the specific shifts it saw, while convolution builds the invariance into the architecture.

Baselines (seed 0): scikit-learn logistic regression 96.7%, scikit-learn `MLPClassifier` 97.2%.

### Quantization and inference cost
From `experiments/benchmark.py` (seed 0, laptop CPU, NumPy):

| | MLP | CNN |
|---|---|---|
| Parameters | 17,226 | 13,706 |
| Weights fp32 → int8 | 67 KB → 17 KB | 54 KB → 14 KB |
| Test acc float → int8 | 99.2% → 99.2% | 97.8% → 97.8% |
| Predictions changed by int8 | 0% | 0% |
| Latency, batch of 360 | ~0.4 ms | ~15 ms |

**Parameters ≠ compute.** The CNN has 20% *fewer* parameters but is about 40× slower, because each conv weight is reused at every pixel position. Param count tells you memory, FLOPs tell you speed. float32 is also about 2× faster than float64 for the MLP.

<details>
<summary>Training curves and confusion matrices</summary>

![MLP curves](results/training_curves_mlp.png)
![CNN curves](results/training_curves_cnn.png)
<img src="results/confusion_matrix_mlp.png" width="380"> <img src="results/confusion_matrix_cnn.png" width="380">
</details>

## Architecture

```
MLP:  64 → Dense 128 → ReLU → Dropout → Dense 64 → ReLU → Dropout → Dense 10 → Softmax
CNN:  1×8×8 → Conv 3×3 (16) → ReLU → MaxPool → Conv 3×3 (32) → ReLU → MaxPool
           → Flatten (128) → Dense 64 → ReLU → Dropout → Dense 10 → Softmax
```

## Project layout

| Path | What it does |
|---|---|
| `src/digitnet/layers.py` | `Dense`, `ReLU`, `Dropout` with hand-written `forward` / `backward` |
| `src/digitnet/conv.py` | `Conv2D` (im2col / col2im), `MaxPool2D` (argmax routing), `Reshape` |
| `src/digitnet/losses.py` | Numerically stable softmax + cross-entropy |
| `src/digitnet/optim.py` | SGD with momentum, Adam with bias correction and weight decay |
| `src/digitnet/quantize.py` | Symmetric per-tensor int8 quantization |
| `src/digitnet/model.py` | `Sequential`, model builders, JSON export (float or int8) |
| `src/digitnet/trainer.py`, `data.py` | Training loop with best-checkpoint selection; data splits and shift augmentation |
| `tests/` | Gradient checks, conv vs SciPy, maxpool routing, quantization error bounds |
| `experiments/ablation.py` | The ablation table and chart above |
| `experiments/benchmark.py` | Quantization, latency, and im2col vs per-pixel-loop timing |
| `demo/` | Browser demo, with a generic JS forward pass over the exported layers |

## Run it

```bash
pip install -r requirements.txt
python -m pytest -v                    # 11 tests
python train.py --model mlp            # ~2 s
python train.py --model cnn            # ~7 s
python experiments/ablation.py         # ~2 min, writes results/ablation.*
python experiments/benchmark.py
cd demo && python -m http.server 8000  # open http://localhost:8000
```

## Limitations and next steps

- 8×8 digits are tiny and the validation set is only 216 images, so "best epoch" selection is noisy. That's why the headline numbers are averaged over seeds.
- The demo's auto-center step undoes most shifts. Turn it off in the demo to see the real robustness gap.
- Next: MNIST (28×28), BatchNorm, and a vectorized col2im (the backward pass still loops over the 9 kernel offsets).
